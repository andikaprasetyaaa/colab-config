"""VRAM Guard: anti-fragmentation, TF memory growth, leak detection & OOM auto-recovery.

Prevents Google Colab runtime crashes/restarts caused by CUDA Out-Of-Memory errors by:
  1. Setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before allocation.
  2. Enabling TensorFlow memory growth (prevents 100% VRAM grab & cuDNN init failure).
  3. Proactively cleaning GPU cache & tracking potential computation-graph tensor leaks.
  4. Wrapping training/inference steps with `oom_safe_step()` + `DynamicBatchTuner` that
     halves micro_batch_size & doubles grad_accum_steps on OOM instead of crashing.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, TypeVar

from ..config import GuardConfig

T = TypeVar("T")


@dataclass
class VRAMSnapshot:
    """Point-in-time GPU memory telemetry."""

    available: bool
    device_name: str
    allocated_gb: float
    reserved_gb: float
    total_gb: float
    free_gb: float
    utilization_ratio: float
    fragmentation_ratio: float
    status: str  # unavailable | ok | warn | critical

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def configure_cuda_allocator(alloc_conf: str = "expandable_segments:True") -> str:
    """Configure PyTorch CUDA allocator environment variable to combat fragmentation."""
    current = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if not current:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
        return alloc_conf
    if alloc_conf not in current:
        merged = f"{current},{alloc_conf}"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = merged
        return merged
    return current


def configure_tf_memory_growth() -> bool:
    """Prevent TensorFlow from greedily reserving 100% of GPU VRAM on import."""
    try:
        import tensorflow as tf  # type: ignore

        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        return bool(gpus)
    except Exception:
        return False


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Detect PyTorch / TensorFlow / CUDA Out-Of-Memory exceptions reliably."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "outofmemoryerror" in name
        or "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or "cudnn_status_alloc_failed" in msg
        or "resource exhausted" in msg
        or "hip out of memory" in msg
    )


class DynamicBatchTuner:
    """Maintains constant effective batch size while shrinking micro-batch size on OOM."""

    def __init__(
        self,
        effective_batch_size: int,
        initial_micro_batch_size: Optional[int] = None,
        min_micro_batch_size: int = 1,
    ) -> None:
        self.effective_batch_size = max(1, int(effective_batch_size))
        self.min_micro_batch_size = max(1, int(min_micro_batch_size))
        self.micro_batch_size = max(
            self.min_micro_batch_size,
            min(
                self.effective_batch_size,
                int(initial_micro_batch_size or self.effective_batch_size),
            ),
        )
        self.oom_events = 0

    @property
    def grad_accum_steps(self) -> int:
        return max(1, math.ceil(self.effective_batch_size / max(1, self.micro_batch_size)))

    def backoff_on_oom(self) -> bool:
        """Halve micro_batch_size to recover from VRAM OOM. Returns False if already at minimum."""
        self.oom_events += 1
        if self.micro_batch_size <= self.min_micro_batch_size:
            return False
        self.micro_batch_size = max(self.min_micro_batch_size, self.micro_batch_size // 2)
        return True

    def state_dict(self) -> Dict[str, int]:
        return {
            "effective_batch_size": self.effective_batch_size,
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "min_micro_batch_size": self.min_micro_batch_size,
            "oom_events": self.oom_events,
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        self.effective_batch_size = max(1, int(data.get("effective_batch_size", self.effective_batch_size)))
        self.min_micro_batch_size = max(1, int(data.get("min_micro_batch_size", self.min_micro_batch_size)))
        self.micro_batch_size = max(
            self.min_micro_batch_size, int(data.get("micro_batch_size", self.micro_batch_size))
        )
        self.oom_events = int(data.get("oom_events", 0))


class VRAMGuard:
    """Real-time GPU VRAM monitor, cache cleaner, leak detector & OOM recovery guard."""

    def __init__(self, config: Optional[GuardConfig] = None) -> None:
        self.config = config or GuardConfig()
        self.recovery_count = 0
        self.cleanup_count = 0

    def initialize_runtime_flags(self) -> Dict[str, Any]:
        """Apply anti-fragmentation & TensorFlow growth settings at session start."""
        result: Dict[str, Any] = {}
        if self.config.configure_cuda_alloc_conf:
            result["PYTORCH_CUDA_ALLOC_CONF"] = configure_cuda_allocator(
                self.config.cuda_alloc_conf
            )
        if self.config.enable_tf_memory_growth:
            result["tf_memory_growth_applied"] = configure_tf_memory_growth()
        return result

    def snapshot(self) -> VRAMSnapshot:
        """Read current VRAM stats from PyTorch CUDA or nvidia-smi fallback."""
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                allocated = torch.cuda.memory_allocated(0) / (1024**3)
                reserved = torch.cuda.memory_reserved(0) / (1024**3)
                free_b, total_b = torch.cuda.mem_get_info(0)
                total = total_b / (1024**3)
                free = free_b / (1024**3)
                used = max(0.0, total - free)
                util = used / total if total > 0 else 0.0
                frag = max(0.0, (reserved - allocated) / total) if total > 0 else 0.0
                status = self._classify_ratio(util)
                return VRAMSnapshot(
                    available=True,
                    device_name=props.name,
                    allocated_gb=round(allocated, 3),
                    reserved_gb=round(reserved, 3),
                    total_gb=round(total, 3),
                    free_gb=round(free, 3),
                    utilization_ratio=round(util, 4),
                    fragmentation_ratio=round(frag, 4),
                    status=status,
                )
        except Exception:
            pass

        # Fallback to nvidia-smi if torch CUDA is absent
        if shutil.which("nvidia-smi"):
            try:
                proc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.used,memory.free,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 4:
                        used_gb = float(parts[1]) / 1024.0
                        free_gb = float(parts[2]) / 1024.0
                        total_gb = float(parts[3]) / 1024.0
                        util = used_gb / total_gb if total_gb > 0 else 0.0
                        return VRAMSnapshot(
                            available=True,
                            device_name=parts[0],
                            allocated_gb=round(used_gb, 3),
                            reserved_gb=round(used_gb, 3),
                            total_gb=round(total_gb, 3),
                            free_gb=round(free_gb, 3),
                            utilization_ratio=round(util, 4),
                            fragmentation_ratio=0.0,
                            status=self._classify_ratio(util),
                        )
            except Exception:
                pass

        return VRAMSnapshot(
            available=False,
            device_name="CPU/None",
            allocated_gb=0.0,
            reserved_gb=0.0,
            total_gb=0.0,
            free_gb=0.0,
            utilization_ratio=0.0,
            fragmentation_ratio=0.0,
            status="unavailable",
        )

    def _classify_ratio(self, ratio: float) -> str:
        if ratio >= self.config.vram_critical_ratio:
            return "critical"
        if ratio >= self.config.vram_warn_ratio:
            return "warn"
        return "ok"

    def cleanup(self, aggressive: bool = True) -> VRAMSnapshot:
        """Reclaim Python objects and release cached CUDA memory blocks."""
        self.cleanup_count += 1
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if aggressive and hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass
        return self.snapshot()

    def check_and_protect(
        self,
        emergency_callback: Optional[Callable[[VRAMSnapshot], None]] = None,
    ) -> VRAMSnapshot:
        """Check live VRAM and proactively free cache or trigger emergency actions."""
        snap = self.snapshot()
        if not snap.available:
            return snap
        if snap.status in ("warn", "critical") or snap.fragmentation_ratio >= 0.25:
            snap = self.cleanup(aggressive=(snap.status == "critical"))
            if snap.status == "critical" and emergency_callback:
                emergency_callback(snap)
        return snap

    def detect_tensor_leaks(self, grad_tensor_threshold: int = 250) -> Dict[str, Any]:
        """Scan GC objects for retained CUDA tensors with live autograd graphs (common Colab leak)."""
        try:
            import torch  # type: ignore
        except ImportError:
            return {"supported": False, "cuda_tensors": 0, "grad_graph_tensors": 0, "suspected_leak": False}

        cuda_tensors = 0
        grad_graph_tensors = 0
        total_bytes = 0
        for obj in gc.get_objects():
            try:
                if torch.is_tensor(obj) and obj.is_cuda:
                    cuda_tensors += 1
                    total_bytes += obj.element_size() * obj.nelement()
                    if getattr(obj, "grad_fn", None) is not None:
                        grad_graph_tensors += 1
            except Exception:
                continue

        return {
            "supported": True,
            "cuda_tensors": cuda_tensors,
            "grad_graph_tensors": grad_graph_tensors,
            "cuda_tensor_mb": round(total_bytes / (1024**2), 2),
            "suspected_leak": grad_graph_tensors >= grad_tensor_threshold,
            "advice": (
                "High count of CUDA tensors holding autograd graph! Ensure metrics/losses use "
                ".detach().item() before appending to Python lists."
                if grad_graph_tensors >= grad_tensor_threshold
                else "No obvious autograd tensor leak detected."
            ),
        }

    def oom_safe_step(
        self,
        step_fn: Callable[[int, int], T],
        tuner: DynamicBatchTuner,
        on_recovery: Optional[Callable[[int, int, BaseException], None]] = None,
        max_retries: int = 6,
    ) -> T:
        """Execute `step_fn(micro_batch_size, grad_accum_steps)` with automatic OOM backoff.

        Prevents CUDA OOM from crashing the training run or forcing a Colab kernel restart.
        """
        attempts = 0
        while True:
            attempts += 1
            try:
                return step_fn(tuner.micro_batch_size, tuner.grad_accum_steps)
            except BaseException as exc:
                if not is_cuda_oom_error(exc):
                    raise
                self.cleanup(aggressive=True)
                if attempts > max_retries or not tuner.backoff_on_oom():
                    raise RuntimeError(
                        f"VRAMGuard exhausted OOM recovery after {attempts} attempts "
                        f"(micro_batch_size={tuner.micro_batch_size}). Enable gradient checkpointing "
                        "or 4-bit/8-bit quantization."
                    ) from exc
                self.recovery_count += 1
                if on_recovery:
                    on_recovery(tuner.micro_batch_size, tuner.grad_accum_steps, exc)
