"""Shared Memory (/dev/shm) & PyTorch DataLoader safety guard for Colab containers."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import GuardConfig


@dataclass
class ShmSnapshot:
    """Telemetry for `/dev/shm` shared memory (Linux/Colab)."""

    applicable: bool
    total_mb: float
    free_mb: float
    cpu_cores: int
    recommended_num_workers: int
    status: str  # ok | low_shm | not_applicable

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ShmGuard:
    """Prevents PyTorch DataLoader `Bus error` crashes caused by small `/dev/shm` in Colab."""

    def __init__(self, config: Optional[GuardConfig] = None) -> None:
        self.config = config or GuardConfig()

    def snapshot(self) -> ShmSnapshot:
        cores = os.cpu_count() or 1
        shm_path = Path("/dev/shm")
        if platform.system() != "Linux" or not shm_path.exists():
            rec = min(self.config.max_dataloader_workers, max(0, cores - 1)) if cores > 1 else 0
            return ShmSnapshot(
                applicable=False,
                total_mb=0.0,
                free_mb=0.0,
                cpu_cores=cores,
                recommended_num_workers=rec,
                status="not_applicable",
            )

        usage = shutil.disk_usage(shm_path)
        total_mb = usage.total / (1024**2)
        free_mb = usage.free / (1024**2)

        if free_mb < self.config.shm_min_free_mb:
            status = "low_shm"
            rec_workers = 0
        else:
            status = "ok"
            # Cap workers to avoid Colab's 2-core thrashing & /dev/shm exhaustion
            shm_cap = max(0, int(free_mb // 512))
            core_cap = max(0, cores - 1) if cores > 1 else 0
            rec_workers = min(self.config.max_dataloader_workers, shm_cap, core_cap)

        return ShmSnapshot(
            applicable=True,
            total_mb=round(total_mb, 1),
            free_mb=round(free_mb, 1),
            cpu_cores=cores,
            recommended_num_workers=rec_workers,
            status=status,
        )

    def recommended_dataloader_kwargs(self, pin_memory: bool = True) -> Dict[str, Any]:
        """Return Colab-safe kwargs ready to unpack into `torch.utils.data.DataLoader`."""
        snap = self.snapshot()
        return {
            "num_workers": snap.recommended_num_workers,
            "pin_memory": bool(pin_memory),
            "persistent_workers": snap.recommended_num_workers > 0,
        }
