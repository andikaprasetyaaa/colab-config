"""Tests for atomic SHA-256 checkpointing, corruption rollback, and cross-runtime continuity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from colab_guardian import ColabGuardian, GuardianConfig
from colab_guardian.checkpoint import AtomicCheckpointer, ProjectState
from colab_guardian.config import CheckpointConfig
from colab_guardian.kernel.hardware import HardwareProfile


class TestCheckpointAndContinuity(unittest.TestCase):
    def test_atomic_checkpoint_rollback_when_latest_file_is_corrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = AtomicCheckpointer(
                checkpoint_dir=root / "ckpts",
                staging_dir=root / "stage",
                config=CheckpointConfig(keep_last=3, verify_sha256=True),
            )

            # Save step 10 (valid)
            s1 = ProjectState(project_name="rollback_test", epoch=1, global_step=10, dataloader_cursor=10)
            s1.custom_data["value"] = "step_10_good"
            rec1 = ckpt.save(s1, metric=0.5)

            # Save step 20 (valid)
            s2 = ProjectState(project_name="rollback_test", epoch=2, global_step=20, dataloader_cursor=20)
            s2.custom_data["value"] = "step_20_corrupted"
            rec2 = ckpt.save(s2, metric=0.3)

            # Simulate Colab killing VM mid-sync -> corrupt latest checkpoint file on Drive!
            latest_file = root / "ckpts" / rec2.filename
            latest_file.write_bytes(b"CORRUPTED_TRUNCATED_DATA")

            loaded = ckpt.load_latest_valid()
            self.assertIsNotNone(loaded)
            state, _extra, loaded_rec = loaded  # type: ignore[misc]
            self.assertEqual(loaded_rec.filename, rec1.filename)
            self.assertEqual(state.global_step, 10)
            self.assertEqual(state.custom_data["value"], "step_10_good")

    def test_full_cross_runtime_death_and_hardware_switch_resume(self) -> None:
        """Simulate Runtime #1 (Tesla T4) dying mid-project -> Runtime #2 (CPU) resuming seamlessly."""
        with tempfile.TemporaryDirectory() as tmp:
            persistent_dir = Path(tmp) / "drive_persistent"
            items = [f"doc_{i}" for i in range(20)]

            t4_hw = HardwareProfile(
                accelerator_type="GPU",
                device_name="Tesla T4",
                tier_tag="T4",
                gpu_count=1,
                vram_total_gb=15.0,
                vram_free_gb=14.0,
                cuda_available=True,
                cuda_healthy=True,
                fp16_supported=True,
                cpu_cores=2,
            )
            cpu_hw = HardwareProfile(
                accelerator_type="CPU",
                device_name="Xeon Fallback CPU",
                tier_tag="CPU",
                gpu_count=0,
                cpu_cores=2,
            )

            # --- Runtime #1 (T4) runs items 0..9 then dies UNGRACEFULLY ---
            cfg1 = GuardianConfig(
                project_name="cross_runtime_test",
                persistent_dir=str(persistent_dir),
                workspace_dir=str(Path(tmp) / "vm1_ssd"),
                enable_watchdog_thread=False,
            )
            cfg1.checkpoint.register_signal_handlers = False
            cfg1.checkpoint.save_every_steps = 5

            g1 = ColabGuardian(config=cfg1)
            g1.heartbeat.beat_once(status="running")  # Simulate active running lease
            state1 = g1.resume_or_init(hardware_override=t4_hw)
            self.assertFalse(g1.resume_report.resumed)  # type: ignore[union-attr]

            processed1 = state1.custom_data.setdefault("done", [])
            for idx, item in g1.iter_resumable(items, state1):
                processed1.append(item)
                g1.step_tick(state1, metric=1.0 / (idx + 1), cursor=idx + 1)
                if len(processed1) == 10:
                    g1.save_checkpoint(state1)
                    break
            # Deliberately do NOT call g1.close() -> lease stays "running" (simulates sudden Colab crash!)

            # Verify heartbeat file still reports "running"
            hb = json.loads((persistent_dir / "heartbeat.json").read_text(encoding="utf-8"))
            self.assertEqual(hb["status"], "running")

            # --- Runtime #2 (brand new VM SSD + switched to CPU fallback!) ---
            cfg2 = GuardianConfig(
                project_name="cross_runtime_test",
                persistent_dir=str(persistent_dir),
                workspace_dir=str(Path(tmp) / "vm2_ssd"),  # Fresh empty VM disk!
                enable_watchdog_thread=False,
            )
            cfg2.checkpoint.register_signal_handlers = False
            cfg2.checkpoint.save_every_steps = 5

            with ColabGuardian(config=cfg2) as g2:
                state2 = g2.resume_or_init(hardware_override=cpu_hw)
                rep2 = g2.resume_report
                assert rep2 is not None
                self.assertTrue(rep2.resumed)
                self.assertTrue(rep2.interrupted_previous_session)
                self.assertTrue(rep2.runtime_switched)
                self.assertEqual(rep2.previous_tier, "T4")
                self.assertEqual(rep2.current_tier, "CPU")
                self.assertEqual(state2.global_step, 10)
                self.assertEqual(state2.dataloader_cursor, 10)

                processed2 = state2.custom_data["done"]
                for idx, item in g2.iter_resumable(items, state2):
                    processed2.append(item)
                    g2.step_tick(state2, metric=1.0 / (idx + 1), cursor=idx + 1)

                g2.finish(state2)
                self.assertTrue(state2.completed)
                self.assertEqual(processed2, items)  # Zero duplicates, zero skipped!
                self.assertEqual(len(state2.runtime_history), 2)
                self.assertEqual(state2.runtime_history[0]["tier_tag"], "T4")
                self.assertEqual(state2.runtime_history[1]["tier_tag"], "CPU")

    def test_pytorch_model_weights_survive_runtime_switch(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("PyTorch not installed")

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "torch_drive"
            cfg = GuardianConfig(
                project_name="torch_resume",
                persistent_dir=str(pdir),
                workspace_dir=str(Path(tmp) / "vm1"),
                enable_watchdog_thread=False,
            )
            cfg.checkpoint.register_signal_handlers = False

            torch.manual_seed(42)
            model1 = nn.Linear(4, 2)
            opt1 = torch.optim.SGD(model1.parameters(), lr=0.1)
            with ColabGuardian(config=cfg) as g1:
                st1 = g1.resume_or_init(model=model1, optimizer=opt1)
                x = torch.ones(2, 4)
                loss = model1(x).sum()
                loss.backward()
                opt1.step()
                st1.global_step = 7
                st1.epoch = 2
                g1.save_checkpoint(st1, metric=float(loss.detach().item()))
                saved_weight = model1.weight.detach().clone()

            # Fresh model on Runtime #2 with different random init
            torch.manual_seed(999)
            model2 = nn.Linear(4, 2)
            opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
            self.assertFalse(torch.allclose(model2.weight, saved_weight))

            cfg2 = GuardianConfig(
                project_name="torch_resume",
                persistent_dir=str(pdir),
                workspace_dir=str(Path(tmp) / "vm2"),
                enable_watchdog_thread=False,
            )
            cfg2.checkpoint.register_signal_handlers = False
            with ColabGuardian(config=cfg2) as g2:
                st2 = g2.resume_or_init(model=model2, optimizer=opt2)
                self.assertEqual(st2.global_step, 7)
                self.assertEqual(st2.epoch, 2)
                self.assertTrue(torch.allclose(model2.weight, saved_weight))


if __name__ == "__main__":
    unittest.main()
