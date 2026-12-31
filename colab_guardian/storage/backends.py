"""Pluggable persistent storage mirrors (Local/Drive primary + optional HF Hub / GCS / S3)."""

from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from .drive_resilience import DriveResilienceManager


class StorageBackend(ABC):
    """Abstract interface for persisting & restoring project checkpoints across runtimes."""

    @abstractmethod
    def push_file(self, local_path: Path, remote_rel_path: str) -> str:
        """Upload/sync a local file to persistent storage and return its identifier."""

    @abstractmethod
    def pull_file(self, remote_rel_path: str, local_dest: Path) -> Path:
        """Download/stage a file from persistent storage into fast local SSD."""

    @abstractmethod
    def exists(self, remote_rel_path: str) -> bool:
        """Check whether a relative path exists in persistent storage."""


class DriveOrLocalBackend(StorageBackend):
    """Primary backend backed by Google Drive (with Errno 107 auto-remount) or local filesystem."""

    def __init__(
        self,
        root_dir: str | Path,
        drive_manager: Optional[DriveResilienceManager] = None,
        verify_checksum: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.drive_manager = drive_manager or DriveResilienceManager(
            staging_dir=self.root_dir / ".staging"
        )
        self.verify_checksum = verify_checksum

    def _resolve(self, remote_rel_path: str) -> Path:
        return self.root_dir / remote_rel_path

    def push_file(self, local_path: Path, remote_rel_path: str) -> str:
        target = self._resolve(remote_rel_path)
        self.drive_manager.atomic_copy_to_persistent(
            local_path, target, verify_checksum=self.verify_checksum
        )
        return str(target)

    def pull_file(self, remote_rel_path: str, local_dest: Path) -> Path:
        src = self._resolve(remote_rel_path)
        local_dest.parent.mkdir(parents=True, exist_ok=True)

        def _copy() -> Path:
            tmp = local_dest.with_name(f".{local_dest.name}.pull_tmp")
            try:
                shutil.copy2(src, tmp)
                tmp.replace(local_dest)
                return local_dest
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

        return self.drive_manager.execute_with_retry(_copy)

    def exists(self, remote_rel_path: str) -> bool:
        return self.drive_manager.execute_with_retry(lambda: self._resolve(remote_rel_path).is_file())


class CloudCliMirrorBackend(StorageBackend):
    """Optional secondary mirror using `gsutil` (GCS) or `aws s3` for multi-runtime / multi-account continuity."""

    def __init__(self, remote_uri: str) -> None:
        self.remote_uri = remote_uri.rstrip("/")
        if self.remote_uri.startswith("gs://"):
            self.provider = "gcs"
        elif self.remote_uri.startswith("s3://"):
            self.provider = "s3"
        else:
            raise ValueError("remote_uri must start with 'gs://' or 's3://'")

    def push_file(self, local_path: Path, remote_rel_path: str) -> str:
        dest = f"{self.remote_uri}/{remote_rel_path.lstrip('/')}"
        cmd = ["gsutil", "cp", str(local_path), dest] if self.provider == "gcs" else ["aws", "s3", "cp", str(local_path), dest]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Cloud mirror upload failed: {proc.stderr.strip()}")
        return dest

    def pull_file(self, remote_rel_path: str, local_dest: Path) -> Path:
        src = f"{self.remote_uri}/{remote_rel_path.lstrip('/')}"
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["gsutil", "cp", src, str(local_dest)] if self.provider == "gcs" else ["aws", "s3", "cp", src, str(local_dest)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Cloud mirror download failed: {proc.stderr.strip()}")
        return local_dest

    def exists(self, remote_rel_path: str) -> bool:
        uri = f"{self.remote_uri}/{remote_rel_path.lstrip('/')}"
        cmd = ["gsutil", "-q", "stat", uri] if self.provider == "gcs" else ["aws", "s3", "ls", uri]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode == 0
