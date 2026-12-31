"""Google Drive FUSE resilience: Errno 107 auto-remount, Local SSD staging & atomic sync.

Directly resolves three top GitHub/StackOverflow Colab issues:
  - `OSError: [Errno 107] Transport endpoint is not connected` (colabtools#3441)
  - `OSError: [Errno 5] Input/output error` (colabtools#510)
  - Slow random reads / pickled file hangs when reading directly from FUSE Drive (colabtools#3136)
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional, TypeVar

from ..config import DriveConfig

T = TypeVar("T")

DRIVE_FUSE_ERRNOS = {
    getattr(errno, "ENOTCONN", 107),
    getattr(errno, "EIO", 5),
    getattr(errno, "ESTALE", 116),
}


def is_drive_fuse_error(exc: BaseException) -> bool:
    """Detect Google Drive FUSE transport / stale mount errors."""
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in DRIVE_FUSE_ERRNOS:
        return True
    msg = str(exc).lower()
    return (
        "transport endpoint is not connected" in msg
        or "input/output error" in msg
        or "stale file handle" in msg
        or "errno 107" in msg
    )


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file incrementally without loading it into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class DriveResilienceManager:
    """Handles Drive mount health, Errno 107 auto-remount, Local SSD staging & safe atomic sync."""

    def __init__(
        self,
        config: Optional[DriveConfig] = None,
        staging_dir: Optional[str | Path] = None,
        remount_hook: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.config = config or DriveConfig()
        self.mount_point = Path(self.config.mount_point)
        self.staging_dir = Path(staging_dir or self.config.local_staging_dir)
        self._remount_hook = remount_hook
        self.remount_count = 0

    def ensure_staging_dir(self) -> Path:
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        return self.staging_dir

    def is_drive_healthy(self, probe_dir: Optional[str | Path] = None) -> bool:
        """Check whether the Google Drive mount point responds cleanly without FUSE hang/error."""
        target = Path(probe_dir) if probe_dir else (self.mount_point / "MyDrive")
        try:
            if not target.exists():
                return False
            # Listing one entry confirms FUSE endpoint is live
            next(target.iterdir(), None)
            return True
        except OSError:
            return False

    def remount(self) -> bool:
        """Attempt to force-remount Google Drive with backoff."""
        self.remount_count += 1
        if self._remount_hook is not None:
            return bool(self._remount_hook(str(self.mount_point)))

        try:
            from google.colab import drive  # type: ignore

            drive.mount(str(self.mount_point), force_remount=True)
            return self.is_drive_healthy()
        except Exception:
            return False

    def execute_with_retry(self, fn: Callable[[], T]) -> T:
        """Run a filesystem operation, automatically remounting Drive if Errno 107/EIO strikes."""
        last_exc: Optional[BaseException] = None
        for attempt in range(self.config.remount_retries + 1):
            try:
                return fn()
            except BaseException as exc:
                if not is_drive_fuse_error(exc) or attempt >= self.config.remount_retries:
                    raise
                last_exc = exc
                time.sleep(self.config.remount_backoff_sec * (attempt + 1))
                self.remount()
        assert last_exc is not None
        raise last_exc

    def atomic_copy_to_persistent(
        self,
        local_src: str | Path,
        persistent_dst: str | Path,
        verify_checksum: bool = True,
    ) -> str:
        """Atomically copy a local SSD file to Drive/persistent storage via `.tmp` + fsync + replace."""
        src = Path(local_src)
        dst = Path(persistent_dst)
        expected_sha = compute_sha256(src)

        def _do_copy() -> str:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_name(f".{dst.name}.cg_tmp_{os.getpid()}")
            try:
                with src.open("rb") as rfh, tmp_dst.open("wb") as wfh:
                    shutil.copyfileobj(rfh, wfh, length=4 * 1024 * 1024)
                    wfh.flush()
                    os.fsync(wfh.fileno())
                if verify_checksum:
                    actual_sha = compute_sha256(tmp_dst)
                    if actual_sha != expected_sha:
                        raise IOError(
                            f"Checksum mismatch during sync: expected {expected_sha}, got {actual_sha}"
                        )
                os.replace(tmp_dst, dst)
                return expected_sha
            finally:
                if tmp_dst.exists():
                    tmp_dst.unlink(missing_ok=True)

        return self.execute_with_retry(_do_copy)

    def stage_file_to_local(
        self,
        persistent_src: str | Path,
        local_name: Optional[str] = None,
    ) -> Path:
        """Copy a file (e.g., checkpoint/pickle/dataset) from slow Drive FUSE to fast Local SSD."""
        src = Path(persistent_src)
        self.ensure_staging_dir()
        dst = self.staging_dir / (local_name or src.name)

        def _do_stage() -> Path:
            tmp_local = dst.with_name(f".{dst.name}.staging_tmp")
            try:
                shutil.copy2(src, tmp_local)
                os.replace(tmp_local, dst)
                return dst
            finally:
                if tmp_local.exists():
                    tmp_local.unlink(missing_ok=True)

        return self.execute_with_retry(_do_stage)

    def stage_and_extract_archive(
        self,
        archive_on_drive: str | Path,
        extract_subdir: str = "dataset",
    ) -> Path:
        """Copy a `.zip` or `.tar.*` archive from Drive to Local SSD and extract it for 10x+ faster I/O."""
        staged_archive = self.stage_file_to_local(archive_on_drive)
        extract_dir = self.ensure_staging_dir() / extract_subdir
        extract_dir.mkdir(parents=True, exist_ok=True)

        name_lower = staged_archive.name.lower()
        if name_lower.endswith(".zip"):
            with zipfile.ZipFile(staged_archive, "r") as zf:
                zf.extractall(extract_dir)
        elif name_lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
            with tarfile.open(staged_archive, "r:*") as tf:
                tf.extractall(extract_dir)
        else:
            raise ValueError(f"Unsupported archive format: {staged_archive.name}")
        return extract_dir

    @staticmethod
    def flush_drive_safely() -> bool:
        """Flush Google Drive FUSE write buffers gracefully at shutdown."""
        try:
            from google.colab import drive  # type: ignore

            drive.flush_and_unmount()
            return True
        except Exception:
            return False
