"""ColabGuardian: Kernel automation, runtime protection & seamless cross-runtime resume."""

from .checkpoint import AtomicCheckpointer, CheckpointRecord, ProjectState
from .config import (
    CheckpointConfig,
    DriveConfig,
    GuardConfig,
    GuardianConfig,
    KernelConfig,
    NotifyConfig,
)
from .env import DependencyManager, PathBridge, SecretVault
from .guards import (
    DiskGuard,
    DynamicBatchTuner,
    RAMGuard,
    ShmGuard,
    ThrottledCellLogger,
    VRAMGuard,
    configure_cuda_allocator,
    configure_tf_memory_growth,
    downcast_dataframe,
    fix_colab_utf8_locale,
)
from .kernel import (
    AdaptedRuntimePlan,
    HardwareDetector,
    HardwareProfile,
    KERNEL_PROFILES,
    KernelSelector,
    NotebookMetadataManager,
)
from .notify import Notifier
from .runtime import ColabGuardian, CrossRuntimeContinuity, ResumeReport, RuntimeHeartbeat
from .scraper import CommunityIssueScraper, IssueAnalyzer, PROBLEM_TAXONOMY
from .storage import CloudCliMirrorBackend, DriveOrLocalBackend, DriveResilienceManager

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AdaptedRuntimePlan",
    "AtomicCheckpointer",
    "CheckpointConfig",
    "CheckpointRecord",
    "CloudCliMirrorBackend",
    "ColabGuardian",
    "CommunityIssueScraper",
    "CrossRuntimeContinuity",
    "DependencyManager",
    "DiskGuard",
    "DriveConfig",
    "DriveOrLocalBackend",
    "DriveResilienceManager",
    "DynamicBatchTuner",
    "GuardConfig",
    "GuardianConfig",
    "HardwareDetector",
    "HardwareProfile",
    "IssueAnalyzer",
    "KERNEL_PROFILES",
    "KernelConfig",
    "KernelSelector",
    "NotebookMetadataManager",
    "Notifier",
    "NotifyConfig",
    "PROBLEM_TAXONOMY",
    "PathBridge",
    "ProjectState",
    "RAMGuard",
    "ResumeReport",
    "RuntimeHeartbeat",
    "SecretVault",
    "ShmGuard",
    "ThrottledCellLogger",
    "VRAMGuard",
    "configure_cuda_allocator",
    "configure_tf_memory_growth",
    "downcast_dataframe",
    "fix_colab_utf8_locale",
]
