"""System RAM Guard: prevents Colab's silent Linux OOM killer kernel restarts.

Reads container cgroup limits (when on Linux/Colab) so it sees the REAL ~12.7 GiB
quota rather than the host machine's physical RAM, runs GC + glibc `malloc_trim(0)`,
and triggers an emergency checkpoint before the kernel is killed.
"""

from __future__ import annotations

import ctypes
import gc
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..config import GuardConfig


@dataclass
class RAMSnapshot:
    """Point-in-time system & process RAM metrics."""

    used_gb: float
    total_gb: float
    available_gb: float
    utilization_ratio: float
    process_rss_gb: float
    cgroup_aware: bool
    status: str  # ok | warn | emergency_checkpoint | critical

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _read_cgroup_memory() -> Optional[tuple[float, float]]:
    """Read (used_bytes, limit_bytes) from Linux cgroup v2 or v1 if running inside a container."""
    if platform.system() != "Linux":
        return None
    # cgroup v2
    v2_max = Path("/sys/fs/cgroup/memory.max")
    v2_cur = Path("/sys/fs/cgroup/memory.current")
    if v2_max.is_file() and v2_cur.is_file():
        try:
            max_txt = v2_max.read_text(encoding="utf-8").strip()
            if max_txt != "max":
                limit_b = float(max_txt)
                used_b = float(v2_cur.read_text(encoding="utf-8").strip())
                if 0 < limit_b < 1e15:
                    return used_b, limit_b
        except Exception:
            pass

    # cgroup v1
    v1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if v1_max.is_file() and v1_cur.is_file():
        try:
            limit_b = float(v1_max.read_text(encoding="utf-8").strip())
            used_b = float(v1_cur.read_text(encoding="utf-8").strip())
            if 0 < limit_b < 1e15:
                return used_b, limit_b
        except Exception:
            pass
    return None


def _windows_memory_bytes() -> Optional[tuple[float, float]]:
    """Zero-dependency Windows physical memory query via kernel32."""
    if platform.system() != "Windows":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            total = float(stat.ullTotalPhys)
            avail = float(stat.ullAvailPhys)
            return max(0.0, total - avail), total
    except Exception:
        return None
    return None


def _proc_meminfo_bytes() -> Optional[tuple[float, float]]:
    p = Path("/proc/meminfo")
    if not p.is_file():
        return None
    total_kb = 0.0
    avail_kb = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            total_kb = float(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = float(line.split()[1])
    if total_kb > 0:
        total_b = total_kb * 1024.0
        used_b = max(0.0, (total_kb - avail_kb) * 1024.0)
        return used_b, total_b
    return None


def _process_rss_gb() -> float:
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 3)
    except Exception:
        pass
    p = Path("/proc/self/status")
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return round(kb / (1024**2), 3)
    return 0.0


def downcast_dataframe(df: Any) -> tuple[Any, Dict[str, float]]:
    """Reduce Pandas DataFrame RAM usage by downcasting numeric & low-cardinality object columns."""
    before_mb = float(df.memory_usage(deep=True).sum()) / (1024**2)
    import pandas as pd  # type: ignore

    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_integer_dtype(dtype):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_float_dtype(dtype):
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif dtype == object and len(df) > 0:
            unique_ratio = df[col].nunique(dropna=True) / max(1, len(df))
            if unique_ratio < 0.35:
                df[col] = df[col].astype("category")

    after_mb = float(df.memory_usage(deep=True).sum()) / (1024**2)
    saved_pct = round((1.0 - (after_mb / before_mb)) * 100.0, 2) if before_mb > 0 else 0.0
    return df, {
        "before_mb": round(before_mb, 2),
        "after_mb": round(after_mb, 2),
        "saved_percent": saved_pct,
    }


class RAMGuard:
    """Monitors container/system RAM and defends against silent Linux OOM kills."""

    def __init__(self, config: Optional[GuardConfig] = None) -> None:
        self.config = config or GuardConfig()
        self.cleanup_count = 0
        self.emergency_triggers = 0

    def snapshot(self) -> RAMSnapshot:
        cgroup = _read_cgroup_memory()
        cgroup_aware = cgroup is not None
        used_b, total_b = 0.0, 0.0

        if cgroup is not None:
            used_b, total_b = cgroup
        else:
            try:
                import psutil  # type: ignore

                vm = psutil.virtual_memory()
                total_b = float(vm.total)
                used_b = float(vm.total - vm.available)
            except Exception:
                fallback = _proc_meminfo_bytes() or _windows_memory_bytes()
                if fallback:
                    used_b, total_b = fallback

        total_gb = total_b / (1024**3) if total_b > 0 else 0.0
        used_gb = used_b / (1024**3) if total_b > 0 else 0.0
        avail_gb = max(0.0, total_gb - used_gb)
        util = used_gb / total_gb if total_gb > 0 else 0.0

        if util >= self.config.ram_critical_ratio:
            status = "critical"
        elif util >= self.config.ram_emergency_checkpoint_ratio:
            status = "emergency_checkpoint"
        elif util >= self.config.ram_warn_ratio:
            status = "warn"
        else:
            status = "ok"

        return RAMSnapshot(
            used_gb=round(used_gb, 3),
            total_gb=round(total_gb, 3),
            available_gb=round(avail_gb, 3),
            utilization_ratio=round(util, 4),
            process_rss_gb=_process_rss_gb(),
            cgroup_aware=cgroup_aware,
            status=status,
        )

    def cleanup(self) -> RAMSnapshot:
        """Run full Python GC and invoke glibc malloc_trim(0) on Linux to return heap pages."""
        self.cleanup_count += 1
        gc.collect()
        if platform.system() == "Linux":
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        return self.snapshot()

    def check_and_protect(
        self,
        emergency_checkpoint_cb: Optional[Callable[[RAMSnapshot], None]] = None,
    ) -> RAMSnapshot:
        """Inspect RAM pressure; clean heap and trigger emergency checkpoint before OOM kill."""
        snap = self.snapshot()
        if snap.status != "ok":
            snap = self.cleanup()
        if snap.status in ("emergency_checkpoint", "critical") and emergency_checkpoint_cb:
            self.emergency_triggers += 1
            emergency_checkpoint_cb(snap)
        return snap
