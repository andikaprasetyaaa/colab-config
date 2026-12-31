"""Tests for kernel metadata auditing, VS Code repair, fallback chain, and hardware adaptation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from colab_guardian.config import KernelConfig
from colab_guardian.kernel.hardware import HardwareProfile
from colab_guardian.kernel.notebook_meta import NotebookMetadataManager
from colab_guardian.kernel.selector import KernelSelector


class TestKernelSelector(unittest.TestCase):
    def test_audit_and_repair_conflicting_notebook_metadata(self) -> None:
        broken_nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "accelerator": "CPU",
                "gpuClass": "standard",
                "colab": {"gpuType": "A100"},
            },
            "cells": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = Path(tmp) / "broken.ipynb"
            nb_path.write_text(json.dumps(broken_nb), encoding="utf-8")

            audit = NotebookMetadataManager.audit_metadata(nb_path)
            self.assertFalse(audit["healthy"])
            self.assertGreaterEqual(len(audit["issues"]), 2)

            selector = KernelSelector()
            repaired = selector.repair_notebook_for_vscode(nb_path)
            self.assertTrue(repaired["healthy"])
            self.assertIsNone(repaired["gpuType"])
            self.assertEqual(repaired["kernelspec"]["name"], "python3")

    def test_fallback_chain_steps_down_cleanly(self) -> None:
        nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = Path(tmp) / "nb.ipynb"
            nb_path.write_text(json.dumps(nb), encoding="utf-8")
            selector = KernelSelector()

            res1 = selector.switch_notebook_kernel_profile(nb_path, "a100_highram")
            self.assertEqual(res1["gpuType"], "A100")
            self.assertEqual(res1["machine_shape"], "hm")

            res2 = selector.fallback_notebook_kernel(nb_path, "a100_highram")
            self.assertEqual(res2["selected_profile"], "l4_highram")
            self.assertEqual(res2["gpuType"], "L4")

            res3 = selector.fallback_notebook_kernel(nb_path, "t4_standard")
            self.assertEqual(res3["selected_profile"], "gpu_any")
            self.assertIsNone(res3["gpuType"])

    def test_hardware_adaptation_keeps_effective_batch_constant_across_switch(self) -> None:
        selector = KernelSelector(KernelConfig(base_batch_size=32, base_vram_gb=15.0))

        t4_hw = HardwareProfile(
            accelerator_type="GPU",
            device_name="Tesla T4",
            tier_tag="T4",
            gpu_count=1,
            vram_total_gb=15.0,
            vram_free_gb=14.5,
            cuda_available=True,
            cuda_healthy=True,
            bf16_supported=False,
            fp16_supported=True,
            cpu_cores=2,
        )
        plan_t4 = selector.select_and_adapt(effective_batch_size=32, hardware=t4_hw)
        self.assertEqual(plan_t4.device_str, "cuda")
        self.assertEqual(plan_t4.precision, "fp16")
        self.assertEqual(plan_t4.micro_batch_size, 32)
        self.assertEqual(plan_t4.grad_accum_steps, 1)

        # Simulate switching to a smaller GPU or CPU fallback
        cpu_hw = HardwareProfile(
            accelerator_type="CPU",
            device_name="Intel Xeon CPU",
            tier_tag="CPU",
            gpu_count=0,
            cpu_cores=2,
        )
        plan_cpu = selector.select_and_adapt(
            effective_batch_size=32, previous_tier="T4", hardware=cpu_hw
        )
        self.assertEqual(plan_cpu.device_str, "cpu")
        self.assertEqual(plan_cpu.precision, "fp32")
        self.assertTrue(plan_cpu.runtime_changed)
        self.assertTrue(plan_cpu.fallback_triggered)
        self.assertEqual(plan_cpu.micro_batch_size * plan_cpu.grad_accum_steps, 32)


if __name__ == "__main__":
    unittest.main()
