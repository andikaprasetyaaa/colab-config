"""Atomic SHA-256 verified Checkpointer with corruption rollback & automatic rotation.

Guarantees that even if Google Colab kills the VM mid-save or Google Drive drops with
Errno 107, the previous valid checkpoint remains untouched and resumable.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import CheckpointConfig
from ..guards.disk_guard import DiskGuard
from ..storage.backends import DriveOrLocalBackend, StorageBackend
from ..storage.drive_resilience import DriveResilienceManager, compute_sha256
from .state import ProjectState, capture_rng_states, restore_rng_states


@dataclass
class CheckpointRecord:
    """Metadata entry stored inside `manifest.json`."""

    filename: str
    format: str  # "torch" | "pickle"
    step: int
    epoch: int
    sha256: str
    size_bytes: int
    metric: Optional[float]
    is_best: bool
    saved_at: str
    runtime_tier: Optional[str] = None


class AtomicCheckpointer:
    """Writes checkpoints to local SSD first, verifies SHA-256, syncs atomically, and rolls back on corruption."""

    MANIFEST_NAME = "manifest.json"

    def __init__(
        self,
        checkpoint_dir: str | Path,
        staging_dir: str | Path,
        config: Optional[CheckpointConfig] = None,
        drive_manager: Optional[DriveResilienceManager] = None,
        mirror_backend: Optional[StorageBackend] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir = Path(staging_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or CheckpointConfig()
        self.drive_manager = drive_manager or DriveResilienceManager(staging_dir=self.staging_dir)
        self.primary_backend = DriveOrLocalBackend(
            root_dir=self.checkpoint_dir,
            drive_manager=self.drive_manager,
            verify_checksum=self.config.verify_sha256,
        )
        self.mirror_backend = mirror_backend
        self.disk_guard = DiskGuard(watch_path=self.checkpoint_dir)
        self._last_save_monotonic = time.monotonic()
        self._last_saved_step = -1

    def should_save(self, current_step: int, force: bool = False) -> bool:
        """Return True if step interval or wall-clock time interval has elapsed."""
        if force:
            return True
        step_due = (
            self.config.save_every_steps > 0
            and current_step > 0
            and current_step != self._last_saved_step
            and (current_step % self.config.save_every_steps == 0)
        )
        time_due = (
            self.config.save_every_seconds > 0
            and (time.monotonic() - self._last_save_monotonic) >= self.config.save_every_seconds
        )
        return step_due or time_due

    def _manifest_path(self) -> Path:
        return self.checkpoint_dir / self.MANIFEST_NAME

    def load_manifest(self) -> Dict[str, Any]:
        """Load checkpoint manifest safely, returning an empty structure if absent or unreadable."""
        mpath = self._manifest_path()
        if not mpath.is_file():
            return {"records": [], "best_filename": None, "best_metric": None}
        try:
            return json.loads(
                self.drive_manager.execute_with_retry(
                    lambda: mpath.read_text(encoding="utf-8")
                )
            )
        except Exception:
            return {"records": [], "best_filename": None, "best_metric": None}

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        local_manifest = self.staging_dir / self.MANIFEST_NAME
        local_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.primary_backend.push_file(local_manifest, self.MANIFEST_NAME)
        if self.mirror_backend is not None:
            try:
                self.mirror_backend.push_file(local_manifest, self.MANIFEST_NAME)
            except Exception:
                pass

    def _is_better_metric(self, new_val: Optional[float], best_val: Optional[float]) -> bool:
        if new_val is None:
            return False
        if best_val is None:
            return True
        if self.config.metric_mode == "max":
            return new_val > best_val
        return new_val < best_val

    def save(
        self,
        state: ProjectState,
        model: Optional[Any] = None,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        extra: Optional[Dict[str, Any]] = None,
        metric: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> CheckpointRecord:
        """Atomically persist full training/project state with SHA-256 verification & rotation."""
        state.touch()
        manifest = self.load_manifest()
        best_metric = manifest.get("best_metric")
        is_best = self._is_better_metric(metric, best_metric)
        if is_best and metric is not None:
            state.best_metric = float(metric)

        use_torch = False
        try:
            import torch  # noqa: F401

            use_torch = any(
                obj is not None and hasattr(obj, "state_dict")
                for obj in (model, optimizer, scheduler, scaler)
            )
        except ImportError:
            use_torch = False

        payload: Dict[str, Any] = {
            "project_state": state.to_dict(),
            "rng_states": capture_rng_states(),
            "extra": extra or {},
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        if model is not None and hasattr(model, "state_dict"):
            payload["model_state_dict"] = model.state_dict()
        if optimizer is not None and hasattr(optimizer, "state_dict"):
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None and hasattr(scheduler, "state_dict"):
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None and hasattr(scaler, "state_dict"):
            payload["scaler_state_dict"] = scaler.state_dict()

        ext = "pt" if use_torch else "pkl"
        suffix = f"_{tag}" if tag else ""
        filename = f"ckpt_e{state.epoch:04d}_s{state.global_step:07d}{suffix}.{ext}"
        local_tmp = self.staging_dir / f".{filename}.writing_{os.getpid()}"
        local_final = self.staging_dir / filename

        try:
            if use_torch:
                import torch  # type: ignore

                torch.save(payload, local_tmp)
            else:
                with local_tmp.open("wb") as fh:
                    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    fh.flush()
                    os.fsync(fh.fileno())
            os.replace(local_tmp, local_final)
        finally:
            if local_tmp.exists():
                local_tmp.unlink(missing_ok=True)

        sha = compute_sha256(local_final)
        size_bytes = local_final.stat().st_size

        # Sync atomically to persistent storage (Drive / Local)
        self.primary_backend.push_file(local_final, filename)

        if is_best:
            best_name = f"ckpt_best.{ext}"
            self.primary_backend.push_file(local_final, best_name)
            manifest["best_filename"] = best_name
            manifest["best_metric"] = float(metric) if metric is not None else None

        if self.mirror_backend is not None:
            try:
                self.mirror_backend.push_file(local_final, filename)
            except Exception:
                pass

        record = CheckpointRecord(
            filename=filename,
            format="torch" if use_torch else "pickle",
            step=state.global_step,
            epoch=state.epoch,
            sha256=sha,
            size_bytes=size_bytes,
            metric=float(metric) if metric is not None else None,
            is_best=is_best,
            saved_at=payload["saved_at"],
            runtime_tier=state.last_runtime_tier,
        )

        # Update manifest (replace existing record with same filename if overwriting same step)
        records: List[Dict[str, Any]] = [
            r for r in (manifest.get("records") or []) if r.get("filename") != filename
        ]
        records.append(asdict(record))
        manifest["records"] = records
        manifest["latest_filename"] = filename
        self._save_manifest(manifest)

        # Clean local staging copy after verified sync so local SSD doesn't fill up
        local_final.unlink(missing_ok=True)

        # Rotate old checkpoints beyond keep_last (preserving best)
        self._rotate_checkpoints(manifest)

        self._last_save_monotonic = time.monotonic()
        self._last_saved_step = state.global_step
        return record

    def _rotate_checkpoints(self, manifest: Dict[str, Any]) -> None:
        records = list(manifest.get("records") or [])
        keep_last = max(1, int(self.config.keep_last))
        best_file = manifest.get("best_filename")

        if len(records) <= keep_last:
            return

        to_keep = records[-keep_last:]
        keep_names = {r["filename"] for r in to_keep}
        if best_file:
            keep_names.add(best_file)

        for old in records[:-keep_last]:
            fname = old.get("filename")
            if fname and fname not in keep_names:
                old_path = self.checkpoint_dir / fname
                try:
                    old_path.unlink(missing_ok=True)
                except Exception:
                    pass

        manifest["records"] = to_keep
        self._save_manifest(manifest)

    def load_latest_valid(
        self,
        model: Optional[Any] = None,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        map_location: str = "cpu",
        restore_rng: bool = True,
    ) -> Optional[Tuple[ProjectState, Dict[str, Any], CheckpointRecord]]:
        """Load the newest SHA-256-verified checkpoint; automatically rolls back if newest is corrupted."""
        manifest = self.load_manifest()
        records = list(manifest.get("records") or [])
        if not records:
            return None

        # Iterate from newest to oldest until a valid, uncorrupted checkpoint is verified
        for rec_dict in reversed(records):
            fname = rec_dict.get("filename")
            if not fname:
                continue
            expected_sha = rec_dict.get("sha256")
            if not self.primary_backend.exists(fname):
                continue

            staged = self.staging_dir / f"resume_{fname}"
            try:
                # Stage to local SSD first! Fixes colabtools#3136 (hang when unpickling directly from Drive)
                self.primary_backend.pull_file(fname, staged)
                if self.config.verify_sha256 and expected_sha:
                    actual_sha = compute_sha256(staged)
                    if actual_sha != expected_sha:
                        staged.unlink(missing_ok=True)
                        continue

                fmt = rec_dict.get("format", "pickle")
                if fmt == "torch":
                    import torch  # type: ignore

                    try:
                        payload = torch.load(staged, map_location=map_location, weights_only=False)
                    except TypeError:
                        payload = torch.load(staged, map_location=map_location)
                else:
                    with staged.open("rb") as fh:
                        payload = pickle.load(fh)

                if model is not None and "model_state_dict" in payload and hasattr(model, "load_state_dict"):
                    model.load_state_dict(payload["model_state_dict"])
                if optimizer is not None and "optimizer_state_dict" in payload and hasattr(optimizer, "load_state_dict"):
                    optimizer.load_state_dict(payload["optimizer_state_dict"])
                if scheduler is not None and "scheduler_state_dict" in payload and hasattr(scheduler, "load_state_dict"):
                    scheduler.load_state_dict(payload["scheduler_state_dict"])
                if scaler is not None and "scaler_state_dict" in payload and hasattr(scaler, "load_state_dict"):
                    scaler.load_state_dict(payload["scaler_state_dict"])
                if restore_rng:
                    restore_rng_states(payload.get("rng_states"))

                state = ProjectState.from_dict(payload["project_state"])
                record = CheckpointRecord(
                    filename=fname,
                    format=fmt,
                    step=int(rec_dict.get("step", state.global_step)),
                    epoch=int(rec_dict.get("epoch", state.epoch)),
                    sha256=str(expected_sha or ""),
                    size_bytes=int(rec_dict.get("size_bytes", 0)),
                    metric=rec_dict.get("metric"),
                    is_best=bool(rec_dict.get("is_best", False)),
                    saved_at=str(rec_dict.get("saved_at", "")),
                    runtime_tier=rec_dict.get("runtime_tier"),
                )
                return state, dict(payload.get("extra") or {}), record
            except Exception:
                # Corrupted or unreadable slot -> fall back seamlessly to previous slot!
                continue
            finally:
                staged.unlink(missing_ok=True)

        return None
