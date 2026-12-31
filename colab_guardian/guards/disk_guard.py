"""Disk Guard: prevents Colab `Errno 28: No space left on device` crashes."""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from ..config import GuardConfig


@dataclass
class DiskSnapshot:
    """Point-in-time local disk usage metrics."""

    path: str
    total_gb: float
    used_gb: float
    free_gb: float
    utilization_ratio: float
    status: str  # ok | warn | cleanup_needed

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DiskGuard:
    """Monitors disk space, prunes old artifacts, and clears safe temporary caches."""

    def __init__(
        self,
        watch_path: str | Path = ".",
        config: Optional[GuardConfig] = None,
    ) -> None:
        self.watch_path = Path(watch_path)
        self.config = config or GuardConfig()
        self.reclaimed_mb_total = 0.0

    def snapshot(self) -> DiskSnapshot:
        target = self.watch_path if self.watch_path.exists() else Path(".")
        usage = shutil.disk_usage(target)
        total_gb = usage.total / (1024**3)
        used_gb = usage.used / (1024**3)
        free_gb = usage.free / (1024**3)
        util = used_gb / total_gb if total_gb > 0 else 0.0

        if util >= self.config.disk_cleanup_ratio or free_gb < self.config.disk_min_free_gb:
            status = "cleanup_needed"
        elif util >= self.config.disk_warn_ratio:
            status = "warn"
        else:
            status = "ok"

        return DiskSnapshot(
            path=str(target),
            total_gb=round(total_gb, 2),
            used_gb=round(used_gb, 2),
            free_gb=round(free_gb, 2),
            utilization_ratio=round(util, 4),
            status=status,
        )

    def cleanup_safe_caches(
        self,
        extra_temp_dirs: Optional[Iterable[str | Path]] = None,
    ) -> Dict[str, Any]:
        """Safely clear pip cache and temporary staging directories to reclaim disk space."""
        candidates: List[Path] = [
            Path.home() / ".cache" / "pip",
            Path("/tmp/colab_guardian_tmp"),
        ]
        if extra_temp_dirs:
            candidates.extend(Path(d) for d in extra_temp_dirs)

        reclaimed_bytes = 0
        cleaned_paths: List[str] = []
        for path in candidates:
            if not path.exists() or not path.is_dir():
                continue
            size_before = self._dir_size_bytes(path)
            for child in list(path.iterdir()):
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                except Exception:
                    continue
            size_after = self._dir_size_bytes(path)
            freed = max(0, size_before - size_after)
            if freed > 0:
                reclaimed_bytes += freed
                cleaned_paths.append(str(path))

        reclaimed_mb = round(reclaimed_bytes / (1024**2), 2)
        self.reclaimed_mb_total += reclaimed_mb
        return {
            "reclaimed_mb": reclaimed_mb,
            "cleaned_paths": cleaned_paths,
            "snapshot_after": self.snapshot().to_dict(),
        }

    def prune_old_files(
        self,
        directory: str | Path,
        pattern: str = "*",
        keep_newest: int = 2,
        protected_names: Optional[Set[str]] = None,
    ) -> List[str]:
        """Delete oldest matching files beyond `keep_newest`, respecting protected best files."""
        target_dir = Path(directory)
        if not target_dir.is_dir():
            return []
        protected = protected_names or set()
        files = [
            p
            for p in target_dir.glob(pattern)
            if p.is_file() and p.name not in protected
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        removed: List[str] = []
        for old_file in files[max(0, keep_newest) :]:
            try:
                old_file.unlink()
                removed.append(str(old_file))
            except Exception:
                continue
        return removed

    @staticmethod
    def _dir_size_bytes(path: Path) -> int:
        total = 0
        for p in path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except Exception:
                continue
        return total
