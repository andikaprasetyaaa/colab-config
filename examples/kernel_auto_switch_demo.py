"""Example: Auditing, repairing (VS Code), and stepping down `.ipynb` kernel profiles."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_guardian import KernelSelector, NotebookMetadataManager


def main() -> None:
    sample_nb = {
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
        nb_path = Path(tmp) / "broken_colab.ipynb"
        nb_path.write_text(json.dumps(sample_nb, indent=2), encoding="utf-8")

        print("1. Audit broken notebook:")
        print(json.dumps(NotebookMetadataManager.audit_metadata(nb_path), indent=2))

        selector = KernelSelector()
        print("\n2. Apply clean A100 High-RAM profile:")
        print(json.dumps(selector.switch_notebook_kernel_profile(nb_path, "a100_highram"), indent=2))

        print("\n3. GPU A100 quota exhausted -> Auto-fallback to next tier:")
        print(json.dumps(selector.fallback_notebook_kernel(nb_path, "a100_highram"), indent=2))

        print("\n4. Repair notebook for VS Code Colab Extension (remove hard GPU pins):")
        print(json.dumps(selector.repair_notebook_for_vscode(nb_path), indent=2))


if __name__ == "__main__":
    main()
