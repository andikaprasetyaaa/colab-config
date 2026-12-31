"""Automated Kernel Selector, Hardware Adaptation & Runtime Switch Planner."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import KernelConfig
from .hardware import HardwareDetector, HardwareProfile
from .notebook_meta import NotebookMetadataManager


@dataclass
class AdaptedRuntimePlan:
    """Computed execution plan adapted to whatever hardware runtime is currently attached."""

    hardware: HardwareProfile
    device_str: str  # "cuda" | "xla" | "cpu"
    precision: str  # "bf16" | "fp16" | "fp32"
    amp_enabled: bool
    effective_batch_size: int
    micro_batch_size: int
    grad_accum_steps: int
    pin_memory: bool
    recommended_num_workers: int
    runtime_changed: bool = False
    previous_tier: Optional[str] = None
    fallback_triggered: bool = False
    advisory_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class KernelSelector:
    """Selects optimal execution backend, adapts hyperparameters on runtime switch, and manages notebook metadata."""

    def __init__(self, config: Optional[KernelConfig] = None) -> None:
        self.config = config or KernelConfig()

    def select_and_adapt(
        self,
        effective_batch_size: Optional[int] = None,
        previous_tier: Optional[str] = None,
        hardware: Optional[HardwareProfile] = None,
    ) -> AdaptedRuntimePlan:
        """Inspect live runtime hardware and compute safe batch size, precision & device."""
        hw = hardware or HardwareDetector.detect(run_cuda_smoke_test=True)
        target_bs = max(1, int(effective_batch_size or self.config.base_batch_size))
        notes: List[str] = list(hw.health_warnings)
        fallback_triggered = False

        # Determine device & precision
        if hw.accelerator_type == "GPU" and hw.cuda_available and hw.cuda_healthy:
            device_str = "cuda"
            if self.config.auto_adapt_precision:
                if hw.bf16_supported:
                    precision = "bf16"
                    amp_enabled = True
                elif hw.fp16_supported:
                    precision = "fp16"
                    amp_enabled = True
                else:
                    precision = "fp32"
                    amp_enabled = False
            else:
                precision = "fp32"
                amp_enabled = False
        elif hw.accelerator_type == "TPU":
            device_str = "xla"
            precision = "bf16" if self.config.auto_adapt_precision else "fp32"
            amp_enabled = self.config.auto_adapt_precision
        else:
            if hw.accelerator_type == "GPU" and not hw.cuda_healthy:
                notes.append(
                    "GPU detected but CUDA context unhealthy; falling back safely to CPU."
                )
            elif not self.config.allow_cpu_fallback:
                raise RuntimeError(
                    "No healthy GPU/TPU accelerator available and allow_cpu_fallback=False."
                )
            device_str = "cpu"
            precision = "fp32"
            amp_enabled = False
            fallback_triggered = True

        # Adapt micro-batch size & gradient accumulation to keep effective_batch_size constant!
        if self.config.auto_adapt_batch_size:
            if device_str == "cuda" and hw.vram_total_gb > 0:
                scale = hw.vram_total_gb / max(1.0, self.config.base_vram_gb)
                scaled_bs = max(1, int(math.floor(target_bs * min(scale, 2.0))))
                # Clamp to power-of-2 or divisor <= target_bs for clean gradient accumulation
                micro_bs = min(target_bs, scaled_bs)
            elif device_str == "xla":
                micro_bs = target_bs
            else:
                # CPU fallback: use smaller micro-batch to avoid System RAM spikes
                micro_bs = max(1, min(target_bs, max(1, target_bs // 4)))
        else:
            micro_bs = target_bs

        grad_accum = max(1, math.ceil(target_bs / max(1, micro_bs)))
        pin_memory = device_str == "cuda"
        recommended_workers = min(2, max(0, hw.cpu_cores - 1)) if hw.cpu_cores > 1 else 0

        runtime_changed = bool(previous_tier and previous_tier != hw.tier_tag)
        if runtime_changed:
            notes.append(
                f"Runtime hardware changed from '{previous_tier}' -> '{hw.tier_tag}'. "
                f"Auto-adapted micro_batch_size={micro_bs}, grad_accum={grad_accum}, "
                f"precision={precision} to continue seamlessly without losing progress."
            )

        return AdaptedRuntimePlan(
            hardware=hw,
            device_str=device_str,
            precision=precision,
            amp_enabled=amp_enabled,
            effective_batch_size=target_bs,
            micro_batch_size=micro_bs,
            grad_accum_steps=grad_accum,
            pin_memory=pin_memory,
            recommended_num_workers=recommended_workers,
            runtime_changed=runtime_changed,
            previous_tier=previous_tier,
            fallback_triggered=fallback_triggered,
            advisory_notes=notes,
        )

    def repair_notebook_for_vscode(self, notebook_path: str | Path) -> Dict[str, Any]:
        """Strip conflicting hardcoded GPU tags that stall the official VS Code Colab extension."""
        return NotebookMetadataManager.apply_profile(notebook_path, "vscode_clean")

    def switch_notebook_kernel_profile(
        self,
        notebook_path: str | Path,
        target_profile: str,
        output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Set a clean Colab kernel/accelerator profile in `.ipynb` metadata."""
        return NotebookMetadataManager.apply_profile(
            notebook_path, target_profile, output_path=output_path
        )

    def fallback_notebook_kernel(
        self,
        notebook_path: str | Path,
        current_profile: str,
        output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Automatically step down a notebook's requested accelerator to the next available tier."""
        nxt = NotebookMetadataManager.next_fallback_profile(current_profile)
        if not nxt:
            raise RuntimeError(f"No lower fallback kernel profile available after '{current_profile}'.")
        result = NotebookMetadataManager.apply_profile(
            notebook_path, nxt, output_path=output_path
        )
        result["selected_profile"] = nxt
        return result

    @staticmethod
    def release_colab_runtime() -> bool:
        """Politely unassign the current Colab runtime once work finishes to preserve GPU quota."""
        try:
            from google.colab import runtime  # type: ignore

            runtime.unassign()
            return True
        except Exception:
            return False
