"""Tests for Google Drive FUSE Errno 107 auto-remount, SSD staging & archive extraction."""

from __future__ import annotations

import errno
import tempfile
import unittest
import zipfile
from pathlib import Path

from colab_guardian.config import DriveConfig
from colab_guardian.storage import DriveResilienceManager, compute_sha256, is_drive_fuse_error


class TestDriveResilience(unittest.TestCase):
    def test_errno_107_triggers_auto_remount_and_succeeds(self) -> None:
        remounts = []
        attempts = {"n": 0}

        def fake_remount(mp: str) -> bool:
            remounts.append(mp)
            return True

        mgr = DriveResilienceManager(
            config=DriveConfig(remount_retries=3, remount_backoff_sec=0.01),
            remount_hook=fake_remount,
        )

        def flaky_drive_write() -> str:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise OSError(
                    getattr(errno, "ENOTCONN", 107),
                    "Transport endpoint is not connected",
                )
            return "synced_ok"

        self.assertTrue(
            is_drive_fuse_error(OSError(107, "Transport endpoint is not connected"))
        )
        res = mgr.execute_with_retry(flaky_drive_write)
        self.assertEqual(res, "synced_ok")
        self.assertEqual(len(remounts), 2)
        self.assertEqual(mgr.remount_count, 2)

    def test_atomic_copy_and_zip_staging_to_local_ssd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_dir = root / "fake_drive"
            drive_dir.mkdir()
            staging_dir = root / "local_ssd"

            mgr = DriveResilienceManager(staging_dir=staging_dir)

            # 1. Atomic copy local -> persistent Drive with SHA-256 verification
            src = root / "model.bin"
            src.write_bytes(b"ColabGuardianWeights123456" * 100)
            dst = drive_dir / "saved" / "model.bin"
            sha = mgr.atomic_copy_to_persistent(src, dst, verify_checksum=True)
            self.assertEqual(sha, compute_sha256(dst))

            # 2. Create dataset archive on Drive, stage & extract to fast local SSD
            zip_path = drive_dir / "dataset.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("train/sample1.txt", "hello colab ssd")
                zf.writestr("train/sample2.txt", "fast local io")

            extracted = mgr.stage_and_extract_archive(zip_path, extract_subdir="my_ds")
            self.assertTrue((extracted / "train" / "sample1.txt").is_file())
            self.assertEqual(
                (extracted / "train" / "sample1.txt").read_text(encoding="utf-8"),
                "hello colab ssd",
            )


if __name__ == "__main__":
    unittest.main()
