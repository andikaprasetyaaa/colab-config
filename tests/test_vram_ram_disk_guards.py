"""Tests for VRAM OOM auto-recovery, RAM guard, Disk guard, SHM guard & Output throttling."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from colab_guardian.config import GuardConfig
from colab_guardian.guards import (
    DiskGuard,
    DynamicBatchTuner,
    RAMGuard,
    ShmGuard,
    ThrottledCellLogger,
    VRAMGuard,
    configure_cuda_allocator,
    fix_colab_utf8_locale,
)


class TestResourceGuards(unittest.TestCase):
    def test_cuda_allocator_env_configuration(self) -> None:
        old = os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        try:
            applied = configure_cuda_allocator("expandable_segments:True")
            self.assertIn("expandable_segments:True", applied)
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], applied)
        finally:
            if old is None:
                os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            else:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = old

    def test_vram_guard_oom_safe_step_recovers_without_crash(self) -> None:
        guard = VRAMGuard(GuardConfig())
        tuner = DynamicBatchTuner(effective_batch_size=32, initial_micro_batch_size=32, min_micro_batch_size=2)
        recoveries = []

        def flaky_cuda_step(micro_bs: int, grad_accum: int) -> tuple[int, int]:
            # Simulate OOM whenever micro_bs > 8 (e.g., model exceeds T4 15GB VRAM)
            if micro_bs > 8:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return micro_bs, grad_accum

        result = guard.oom_safe_step(
            flaky_cuda_step,
            tuner,
            on_recovery=lambda bs, acc, exc: recoveries.append((bs, acc)),
        )
        self.assertEqual(result, (8, 4))
        self.assertEqual(tuner.micro_batch_size, 8)
        self.assertEqual(tuner.grad_accum_steps, 4)
        self.assertEqual(len(recoveries), 2)  # 32 -> 16 -> 8
        self.assertEqual(guard.recovery_count, 2)

    def test_ram_guard_snapshot_and_cleanup(self) -> None:
        guard = RAMGuard()
        snap = guard.snapshot()
        self.assertGreater(snap.total_gb, 0.0)
        self.assertGreaterEqual(snap.utilization_ratio, 0.0)
        self.assertLessEqual(snap.utilization_ratio, 1.0)
        after = guard.cleanup()
        self.assertEqual(guard.cleanup_count, 1)
        self.assertGreater(after.total_gb, 0.0)

    def test_disk_guard_pruning_and_cache_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = DiskGuard(watch_path=root)
            snap = guard.snapshot()
            self.assertGreater(snap.total_gb, 0.0)

            # Create 5 files with staggered mtimes; keep newest 2 + 1 protected
            for i in range(5):
                f = root / f"ckpt_{i}.pt"
                f.write_bytes(b"x" * 1024)
                os.utime(f, (time.time() - (10 - i) * 10, time.time() - (10 - i) * 10))

            removed = guard.prune_old_files(
                root, pattern="ckpt_*.pt", keep_newest=2, protected_names={"ckpt_0.pt"}
            )
            remaining = sorted(p.name for p in root.glob("ckpt_*.pt"))
            self.assertEqual(remaining, ["ckpt_0.pt", "ckpt_3.pt", "ckpt_4.pt"])
            self.assertEqual(len(removed), 2)

            # Cache cleanup on temp dir
            cache_dir = root / "tmp_cache"
            cache_dir.mkdir()
            (cache_dir / "junk.bin").write_bytes(b"0" * (256 * 1024))
            res = guard.cleanup_safe_caches(extra_temp_dirs=[cache_dir])
            self.assertGreaterEqual(res["reclaimed_mb"], 0.2)

    def test_shm_guard_and_throttled_cell_logger_and_utf8(self) -> None:
        shm = ShmGuard()
        kwargs = shm.recommended_dataloader_kwargs(pin_memory=False)
        self.assertIn("num_workers", kwargs)
        self.assertGreaterEqual(kwargs["num_workers"], 0)
        self.assertTrue(fix_colab_utf8_locale())

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "train.log"
            logger = ThrottledCellLogger(
                log_file=log_file, max_cell_lines=10, min_interval_sec=60.0
            )
            emitted_1 = logger.log("step 1")
            emitted_2 = logger.log("step 2")  # throttled on stdout, still written to file
            emitted_3 = logger.log("step 3", force_display=True)
            self.assertTrue(emitted_1)
            self.assertFalse(emitted_2)
            self.assertTrue(emitted_3)
            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
