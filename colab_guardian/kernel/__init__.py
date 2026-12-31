"""Kernel selection, hardware probing, and `.ipynb` metadata automation."""

from .hardware import HardwareDetector, HardwareProfile
from .notebook_meta import KERNEL_PROFILES, NotebookKernelProfile, NotebookMetadataManager
from .selector import AdaptedRuntimePlan, KernelSelector

__all__ = [
    "AdaptedRuntimePlan",
    "HardwareDetector",
    "HardwareProfile",
    "KERNEL_PROFILES",
    "KernelSelector",
    "NotebookKernelProfile",
    "NotebookMetadataManager",
]
