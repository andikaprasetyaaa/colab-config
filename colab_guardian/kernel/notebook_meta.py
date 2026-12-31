"""Automated Jupyter/Colab `.ipynb` kernel & accelerator metadata manager.

Fixes real netizen bugs:
  - Conflicting/stale `accelerator`, `gpuClass`, `colab.gpuType` causing VS Code Colab
    extension to hang on "Assigning server..." or fail when a tier is out of stock.
  - Automating runtime profile switching across `.ipynb` files (A100 -> L4 -> T4 -> TPU -> CPU).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class NotebookKernelProfile:
    """Standardized Colab + Jupyter notebook metadata preset."""

    name: str
    accelerator: Optional[str]  # "GPU" | "TPU" | None (CPU)
    gpu_class: Optional[str] = None  # "standard" | "premium"
    gpu_type: Optional[str] = None  # "T4" | "V100" | "L4" | "A100"
    machine_shape: Optional[str] = None  # "hm" (High-RAM) | None
    kernel_name: str = "python3"
    kernel_display_name: str = "Python 3"


KERNEL_PROFILES: Dict[str, NotebookKernelProfile] = {
    "a100_highram": NotebookKernelProfile(
        name="a100_highram",
        accelerator="GPU",
        gpu_class="premium",
        gpu_type="A100",
        machine_shape="hm",
    ),
    "l4_highram": NotebookKernelProfile(
        name="l4_highram",
        accelerator="GPU",
        gpu_class="premium",
        gpu_type="L4",
        machine_shape="hm",
    ),
    "v100_standard": NotebookKernelProfile(
        name="v100_standard",
        accelerator="GPU",
        gpu_class="premium",
        gpu_type="V100",
    ),
    "t4_standard": NotebookKernelProfile(
        name="t4_standard",
        accelerator="GPU",
        gpu_class="standard",
        gpu_type="T4",
    ),
    "gpu_any": NotebookKernelProfile(
        name="gpu_any",
        accelerator="GPU",
        gpu_class="standard",
        gpu_type=None,  # Avoids hard-locking a specific out-of-stock GPU SKU
    ),
    "tpu_v2": NotebookKernelProfile(
        name="tpu_v2",
        accelerator="TPU",
        gpu_class=None,
        gpu_type=None,
    ),
    "cpu_highram": NotebookKernelProfile(
        name="cpu_highram",
        accelerator=None,
        machine_shape="hm",
    ),
    "cpu_standard": NotebookKernelProfile(
        name="cpu_standard",
        accelerator=None,
    ),
    "vscode_clean": NotebookKernelProfile(
        name="vscode_clean",
        accelerator=None,
        gpu_class=None,
        gpu_type=None,
        machine_shape=None,
    ),
}


class NotebookMetadataManager:
    """Reads, audits, repairs, and rewrites `.ipynb` kernel/accelerator metadata."""

    @staticmethod
    def load_notebook(path: str | Path) -> Dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def save_notebook(path: str | Path, nb: Dict[str, Any]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def audit_metadata(cls, path: str | Path) -> Dict[str, Any]:
        """Detect stale, conflicting, or risky Colab/VS Code kernel metadata."""
        nb = cls.load_notebook(path)
        meta = nb.get("metadata") or {}
        colab = meta.get("colab") or {}
        kernelspec = meta.get("kernelspec") or {}
        issues: List[str] = []

        accel = meta.get("accelerator")
        gpu_class = meta.get("gpuClass")
        gpu_type = colab.get("gpuType")

        if gpu_type and accel != "GPU":
            issues.append(
                f"Conflict: colab.gpuType='{gpu_type}' set while metadata.accelerator='{accel}'."
            )
        if gpu_class and accel != "GPU":
            issues.append(
                f"Conflict: metadata.gpuClass='{gpu_class}' set without accelerator='GPU'."
            )
        if gpu_type in ("A100", "L4", "V100") and gpu_class == "standard":
            issues.append(
                f"Mismatch: gpuType='{gpu_type}' typically requires gpuClass='premium', found 'standard'."
            )
        if not kernelspec.get("name"):
            issues.append("Missing metadata.kernelspec.name (defaults to python3 recommended).")
        if gpu_type in ("A100", "L4", "V100"):
            issues.append(
                f"Hard GPU pin '{gpu_type}' may hang VS Code Colab extension ('Assigning server...') "
                "if tier quota or regional capacity is exhausted."
            )

        return {
            "notebook": str(path),
            "kernelspec": kernelspec,
            "accelerator": accel,
            "gpuClass": gpu_class,
            "gpuType": gpu_type,
            "machine_shape": colab.get("machine_shape"),
            "issues": issues,
            "healthy": len(issues) == 0,
        }

    @classmethod
    def apply_profile(
        cls,
        path: str | Path,
        profile_name: str,
        output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Apply a clean, non-conflicting kernel/accelerator preset to an `.ipynb` file."""
        if profile_name not in KERNEL_PROFILES:
            raise ValueError(
                f"Unknown profile '{profile_name}'. Valid: {sorted(KERNEL_PROFILES)}"
            )
        profile = KERNEL_PROFILES[profile_name]
        nb = cls.load_notebook(path)
        meta = nb.setdefault("metadata", {})
        meta["kernelspec"] = {
            "name": profile.kernel_name,
            "display_name": profile.kernel_display_name,
            "language": "python",
        }
        colab = meta.setdefault("colab", {})
        colab.setdefault("provenance", [])

        # Clear stale accelerator keys first
        for key in ("accelerator", "gpuClass"):
            meta.pop(key, None)
        for key in ("gpuType", "machine_shape"):
            colab.pop(key, None)

        if profile.accelerator:
            meta["accelerator"] = profile.accelerator
        if profile.gpu_class:
            meta["gpuClass"] = profile.gpu_class
        if profile.gpu_type:
            colab["gpuType"] = profile.gpu_type
        if profile.machine_shape:
            colab["machine_shape"] = profile.machine_shape

        dest = Path(output_path) if output_path else Path(path)
        cls.save_notebook(dest, nb)
        return cls.audit_metadata(dest)

    @classmethod
    def next_fallback_profile(cls, current_profile: str) -> Optional[str]:
        """Return the next lower-tier fallback profile when GPU quota/capacity runs out."""
        chain = ["a100_highram", "l4_highram", "v100_standard", "t4_standard", "gpu_any", "tpu_v2", "cpu_highram", "cpu_standard"]
        if current_profile not in chain:
            return "t4_standard"
        idx = chain.index(current_profile)
        return chain[idx + 1] if idx + 1 < len(chain) else None
