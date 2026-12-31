"""ColabGuardian master controller unifying kernel selection, guards, checkpointing & resume."""

from __future__ import annotations

import atexit
import signal
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple, TypeVar

from ..checkpoint.manager import AtomicCheckpointer, CheckpointRecord
from ..checkpoint.state import ProjectState
from ..config import GuardianConfig
from ..env.dep_manager import DependencyManager
from ..env.path_bridge import PathBridge
from ..env.secrets import SecretVault
from ..guards.disk_guard import DiskGuard
from ..guards.output_guard import ThrottledCellLogger, fix_colab_utf8_locale
from ..guards.ram_guard import RAMGuard
from ..guards.shm_guard import ShmGuard
from ..guards.vram_guard import DynamicBatchTuner, VRAMGuard
from ..kernel.selector import AdaptedRuntimePlan, KernelSelector
from ..notify.notifier import Notifier
from ..storage.backends import StorageBackend
from ..storage.drive_resilience import DriveResilienceManager
from .continuity import CrossRuntimeContinuity, ResumeReport
from .heartbeat import RuntimeHeartbeat

T = TypeVar("T")


class ColabGuardian:
    """All-in-one resilience controller for Google Colab & hybrid ML/Python workloads.

    Capabilities:
      - Automatic kernel/hardware probing, `.ipynb` metadata fixing, and batch/precision adaptation
      - VRAM, System RAM, Disk, `/dev/shm`, Cell Output, and UTF-8 locale protection
      - Google Drive `Errno 107` auto-remount + Local SSD staging
      - Atomic SHA-256 verified checkpointing with corruption rollback & SIGTERM/SIGINT flush
      - Seamless Cross-Runtime Auto-Resume (continues exact step/cursor after switching runtime!)
    """

    def __init__(
        self,
        config: Optional[GuardianConfig] = None,
        mirror_backend: Optional[StorageBackend] = None,
        remount_hook: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.config = config or GuardianConfig()
        self.session_id = uuid.uuid4().hex[:10]
        self._save_lock = threading.Lock()
        self._active_state: Optional[ProjectState] = None
        self._active_objects: Dict[str, Any] = {}
        self._closed = False

        # 1. Fix Colab UTF-8 locale bug (colabtools#3409) immediately
        fix_colab_utf8_locale()

        # 2. Initialize VRAM flags early (PYTORCH_CUDA_ALLOC_CONF & TF memory growth)
        self.vram_guard = VRAMGuard(config=self.config.guards)
        self.runtime_flags = self.vram_guard.initialize_runtime_flags()

        # 3. Environment & PathBridge
        self.paths = PathBridge(
            project_name=self.config.project_name,
            persistent_override=self.config.persistent_dir,
            work_override=self.config.workspace_dir,
            drive_mount_point=self.config.drive.mount_point,
            drive_subdir=self.config.drive.drive_subdir,
        )

        # 4. Secrets & Notifier
        self.secrets = SecretVault(
            dotenv_paths=[
                self.paths.persistent_dir / ".env",
                Path.cwd() / ".env",
            ]
        )
        # Fill notifier tokens from SecretVault if not explicitly provided
        if not self.config.notify.discord_webhook_url:
            self.config.notify.discord_webhook_url = self.secrets.get("COLAB_GUARDIAN_DISCORD_WEBHOOK")
        if not self.config.notify.telegram_bot_token:
            self.config.notify.telegram_bot_token = self.secrets.get("COLAB_GUARDIAN_TELEGRAM_TOKEN")
        if not self.config.notify.telegram_chat_id:
            self.config.notify.telegram_chat_id = self.secrets.get("COLAB_GUARDIAN_TELEGRAM_CHAT_ID")
        if not self.config.notify.generic_webhook_url:
            self.config.notify.generic_webhook_url = self.secrets.get("COLAB_GUARDIAN_WEBHOOK_URL")

        self.notifier = Notifier(
            config=self.config.notify,
            log_path=self.paths.logs_dir / "events.jsonl",
            secret_vault=self.secrets,
        )

        # 5. Drive resilience, resource guards, dependency manager & cell logger
        self.drive = DriveResilienceManager(
            config=self.config.drive,
            staging_dir=self.paths.work_dir / "staging",
            remount_hook=remount_hook,
        )
        self.ram_guard = RAMGuard(config=self.config.guards)
        self.disk_guard = DiskGuard(watch_path=self.paths.work_dir, config=self.config.guards)
        self.shm_guard = ShmGuard(config=self.config.guards)
        self.deps = DependencyManager(wheelhouse_dir=self.paths.wheelhouse_dir, quiet=True)
        self.logger = ThrottledCellLogger(
            log_file=self.paths.logs_dir / "runtime.log",
            max_cell_lines=self.config.guards.max_cell_lines,
            min_interval_sec=self.config.guards.min_log_interval_sec,
        )

        # 6. Kernel selector & Atomic Checkpointer
        self.kernel_selector = KernelSelector(config=self.config.kernel)
        self.checkpointer = AtomicCheckpointer(
            checkpoint_dir=self.paths.checkpoint_dir,
            staging_dir=self.paths.work_dir / "ckpt_staging",
            config=self.config.checkpoint,
            drive_manager=self.drive,
            mirror_backend=mirror_backend,
        )

        # 7. Heartbeat watchdog & Continuity engine
        self.heartbeat = RuntimeHeartbeat(
            heartbeat_file=self.paths.persistent_dir / "heartbeat.json",
            session_id=self.session_id,
            vram_guard=self.vram_guard,
            ram_guard=self.ram_guard,
            disk_guard=self.disk_guard,
            shm_guard=self.shm_guard,
            notifier=self.notifier,
            interval_sec=self.config.heartbeat_interval_sec,
            emergency_save_cb=self._handle_emergency_save,
        )
        self.continuity = CrossRuntimeContinuity(
            project_name=self.config.project_name,
            checkpointer=self.checkpointer,
            kernel_selector=self.kernel_selector,
            env=self.paths.env,
            heartbeat=self.heartbeat,
        )

        # Runtime state populated upon resume_or_init()
        self.plan: Optional[AdaptedRuntimePlan] = None
        self.tuner: Optional[DynamicBatchTuner] = None
        self.resume_report: Optional[ResumeReport] = None

        if self.config.checkpoint.register_signal_handlers:
            self._install_shutdown_hooks()
        if self.config.enable_watchdog_thread:
            self.heartbeat.start()

    @classmethod
    def quick_start(
        cls,
        project_name: str,
        persistent_dir: Optional[str | Path] = None,
        base_batch_size: int = 32,
        save_every_steps: int = 100,
        save_every_seconds: float = 300.0,
        enable_watchdog: bool = True,
    ) -> "ColabGuardian":
        """One-line constructor with sensible defaults for Colab notebooks."""
        cfg = GuardianConfig.from_env(project_name=project_name)
        if persistent_dir is not None:
            cfg.persistent_dir = str(persistent_dir)
        cfg.kernel.base_batch_size = base_batch_size
        cfg.checkpoint.save_every_steps = save_every_steps
        cfg.checkpoint.save_every_seconds = save_every_seconds
        cfg.enable_watchdog_thread = enable_watchdog
        return cls(config=cfg)

    def _install_shutdown_hooks(self) -> None:
        atexit.register(self.close)
        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGTERM", "SIGINT"):
                sig = getattr(signal, sig_name, None)
                if sig is None:
                    continue
                prev_handler = signal.getsignal(sig)

                def _make_handler(s_name: str, prev: Any) -> Any:
                    def _handler(signum: int, frame: Any) -> None:
                        self._handle_emergency_save(f"signal_{s_name}")
                        if callable(prev) and prev not in (signal.SIG_DFL, signal.SIG_IGN):
                            prev(signum, frame)
                        elif s_name == "SIGINT":
                            raise KeyboardInterrupt
                        else:
                            raise SystemExit(128 + signum)

                    return _handler

                try:
                    signal.signal(sig, _make_handler(sig_name, prev_handler))
                except Exception:
                    pass

    def _handle_emergency_save(self, reason: str) -> None:
        """Persist active state immediately when RAM/VRAM spikes or SIGTERM/SIGINT arrives."""
        if self._active_state is None:
            return
        with self._save_lock:
            try:
                self._active_state.custom_data["last_emergency_reason"] = reason
                self.checkpointer.save(
                    state=self._active_state,
                    model=self._active_objects.get("model"),
                    optimizer=self._active_objects.get("optimizer"),
                    scheduler=self._active_objects.get("scheduler"),
                    scaler=self._active_objects.get("scaler"),
                    tag=f"emergency_{reason}",
                )
                self.notifier.notify(
                    "EMERGENCY_CHECKPOINT",
                    f"Saved emergency checkpoint at step {self._active_state.global_step} (reason={reason}).",
                    level="warning",
                    force=True,
                )
            except Exception:
                pass

    def resume_or_init(
        self,
        model: Optional[Any] = None,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        effective_batch_size: Optional[int] = None,
        restore_rng: bool = True,
        hardware_override: Optional[Any] = None,
    ) -> ProjectState:
        """Load the latest verified checkpoint (if any), adapt to this runtime, and register active objects."""
        bs = effective_batch_size or self.config.kernel.base_batch_size
        state, plan, tuner, _extra, report = self.continuity.resume_or_initialize(
            effective_batch_size=bs,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=restore_rng,
            hardware_override=hardware_override,
        )
        self.plan = plan
        self.tuner = tuner
        self.resume_report = report
        self._active_state = state
        self._active_objects = {
            "model": model,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "scaler": scaler,
        }

        event = "SESSION_RESUMED" if report.resumed else "SESSION_STARTED"
        msg = (
            f"Project '{self.config.project_name}' {event.lower()} on {plan.hardware.device_name} "
            f"({plan.hardware.tier_tag}) at epoch={state.epoch}, step={state.global_step}, "
            f"micro_bs={tuner.micro_batch_size}, grad_accum={tuner.grad_accum_steps}, precision={plan.precision}."
        )
        if report.runtime_switched:
            msg += f" [Runtime switched: {report.previous_tier} -> {report.current_tier}]"
        self.logger.log(msg, force_display=True)
        self.notifier.notify(event, msg, metadata=plan.to_dict(), force=True)
        return state

    def oom_safe_step(self, step_fn: Callable[[int, int], T]) -> T:
        """Execute a training/inference step with automatic CUDA OOM recovery & batch-size backoff."""
        if self.tuner is None:
            self.tuner = DynamicBatchTuner(self.config.kernel.base_batch_size)

        def _on_recovery(new_bs: int, new_accum: int, exc: BaseException) -> None:
            if self._active_state is not None:
                self._active_state.tuner_state = self.tuner.state_dict()  # type: ignore[union-attr]
            msg = (
                f"Recovered from CUDA OOM without restarting runtime! "
                f"Adjusted micro_batch_size={new_bs}, grad_accum_steps={new_accum} ({type(exc).__name__})."
            )
            self.logger.log(msg, force_display=True)
            self.notifier.notify("OOM_RECOVERED", msg, level="warning", force=True)

        return self.vram_guard.oom_safe_step(
            step_fn=step_fn,
            tuner=self.tuner,
            on_recovery=_on_recovery,
        )

    def save_checkpoint(
        self,
        state: Optional[ProjectState] = None,
        metric: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
        tag: Optional[str] = None,
    ) -> CheckpointRecord:
        """Explicitly save an atomic SHA-256 verified checkpoint."""
        target_state = state or self._active_state
        if target_state is None:
            raise RuntimeError("No active ProjectState. Call resume_or_init() first.")
        if self.tuner is not None:
            target_state.tuner_state = self.tuner.state_dict()
        with self._save_lock:
            rec = self.checkpointer.save(
                state=target_state,
                model=self._active_objects.get("model"),
                optimizer=self._active_objects.get("optimizer"),
                scheduler=self._active_objects.get("scheduler"),
                scaler=self._active_objects.get("scaler"),
                extra=extra,
                metric=metric,
                tag=tag,
            )
        self.logger.log(
            f"Checkpoint saved atomically: {rec.filename} (step={rec.step}, sha256={rec.sha256[:10]}...)",
            force_display=False,
        )
        return rec

    def step_tick(
        self,
        state: Optional[ProjectState] = None,
        metric: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
        force_save: bool = False,
        cursor: Optional[int] = None,
    ) -> Optional[CheckpointRecord]:
        """Call once per step: advances cursor if given, enforces RAM/VRAM/Disk guards, and checkpoints when due."""
        target_state = state or self._active_state
        if target_state is None:
            raise RuntimeError("No active ProjectState. Call resume_or_init() first.")
        if cursor is not None and cursor > target_state.dataloader_cursor:
            delta = cursor - target_state.dataloader_cursor
            target_state.dataloader_cursor = cursor
            target_state.global_step += delta
        if metric is not None:
            target_state.record_metric(self.config.checkpoint.metric_name, metric)

        # Lightweight proactive protection
        self.vram_guard.check_and_protect()
        self.ram_guard.check_and_protect(
            emergency_checkpoint_cb=lambda _s: self._handle_emergency_save("ram_guard")
        )

        if self.checkpointer.should_save(target_state.global_step, force=force_save):
            return self.save_checkpoint(state=target_state, metric=metric, extra=extra)
        return None

    def iter_resumable(
        self,
        items: Sequence[T],
        state: Optional[ProjectState] = None,
    ) -> Iterator[Tuple[int, T]]:
        """Yield `(index, item)` starting from `state.dataloader_cursor` across runtime switches."""
        target_state = state or self._active_state
        if target_state is None:
            raise RuntimeError("No active ProjectState. Call resume_or_init() first.")
        return self.continuity.iter_resumable(items, target_state)

    def ensure_packages(self, packages: Sequence[str], preserve_core: bool = True) -> Dict[str, Any]:
        """Install extra packages fast from Drive wheelhouse without breaking NumPy/CUDA."""
        return self.deps.ensure_packages(packages, preserve_core=preserve_core)

    def stage_dataset(self, archive_path: str | Path, subdir: str = "dataset") -> Path:
        """Copy & extract an archive from slow Google Drive into fast local SSD."""
        return self.drive.stage_and_extract_archive(archive_path, extract_subdir=subdir)

    def recommended_dataloader_kwargs(self) -> Dict[str, Any]:
        """Return safe PyTorch DataLoader kwargs avoiding Colab `/dev/shm` Bus errors."""
        pin = bool(self.plan and self.plan.pin_memory)
        return self.shm_guard.recommended_dataloader_kwargs(pin_memory=pin)

    def doctor_report(self) -> Dict[str, Any]:
        """Run full health diagnostics across hardware, VRAM, RAM, Disk, SHM, Drive & deps."""
        plan = self.plan or self.kernel_selector.select_and_adapt()
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "kind": self.paths.env.kind,
                "is_colab": self.paths.env.is_colab,
                "is_headless_ide": self.paths.env.is_headless_ide,
                "os": self.paths.env.os_name,
                "python": self.paths.env.python_version,
                "work_dir": str(self.paths.work_dir),
                "persistent_dir": str(self.paths.persistent_dir),
            },
            "runtime_flags": self.runtime_flags,
            "hardware_plan": plan.to_dict(),
            "vram": self.vram_guard.snapshot().to_dict(),
            "ram": self.ram_guard.snapshot().to_dict(),
            "disk": self.disk_guard.snapshot().to_dict(),
            "shm": self.shm_guard.snapshot().to_dict(),
            "drive_healthy": self.drive.is_drive_healthy(),
            "dependency_audit": self.deps.audit_core_environment().__dict__,
            "manifest": self.checkpointer.load_manifest(),
        }

    def finish(
        self,
        state: Optional[ProjectState] = None,
        metric: Optional[float] = None,
        unassign_runtime: Optional[bool] = None,
    ) -> Optional[CheckpointRecord]:
        """Mark project complete, save final checkpoint, notify user, and optionally release GPU quota."""
        target_state = state or self._active_state
        rec: Optional[CheckpointRecord] = None
        if target_state is not None:
            target_state.completed = True
            if target_state.runtime_history:
                target_state.runtime_history[-1]["end_step"] = target_state.global_step
                target_state.runtime_history[-1]["ended_at"] = datetime.now(timezone.utc).isoformat()
                target_state.runtime_history[-1]["end_reason"] = "completed"
            rec = self.save_checkpoint(state=target_state, metric=metric, tag="final")
            self.notifier.notify(
                "TRAINING_COMPLETE",
                f"Project '{self.config.project_name}' completed at step {target_state.global_step}!",
                level="info",
                force=True,
            )

        self.close(final_status="completed")

        should_unassign = (
            self.config.kernel.auto_unassign_on_finish
            if unassign_runtime is None
            else unassign_runtime
        )
        if should_unassign:
            self.kernel_selector.release_colab_runtime()
        return rec

    def close(self, final_status: str = "stopped_cleanly") -> None:
        if self._closed:
            return
        self._closed = True
        self.heartbeat.stop(final_status=final_status)

    def __enter__(self) -> "ColabGuardian":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None and self._active_state is not None:
            self._handle_emergency_save(f"exception_{exc_type.__name__}")
            self.close(final_status=f"error_{exc_type.__name__}")
        else:
            self.close(final_status="stopped_cleanly")
