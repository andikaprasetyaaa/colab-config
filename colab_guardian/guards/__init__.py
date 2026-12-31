"""Resource & stability guards preventing Colab runtime restarts and freezes."""

from .disk_guard import DiskGuard, DiskSnapshot
from .output_guard import ThrottledCellLogger, fix_colab_utf8_locale
from .ram_guard import RAMGuard, RAMSnapshot, downcast_dataframe
from .shm_guard import ShmGuard, ShmSnapshot
from .vram_guard import (
    DynamicBatchTuner,
    VRAMGuard,
    VRAMSnapshot,
    configure_cuda_allocator,
    configure_tf_memory_growth,
    is_cuda_oom_error,
)

__all__ = [
    "DiskGuard",
    "DiskSnapshot",
    "DynamicBatchTuner",
    "RAMGuard",
    "RAMSnapshot",
    "ShmGuard",
    "ShmSnapshot",
    "ThrottledCellLogger",
    "VRAMGuard",
    "VRAMSnapshot",
    "configure_cuda_allocator",
    "configure_tf_memory_growth",
    "downcast_dataframe",
    "fix_colab_utf8_locale",
    "is_cuda_oom_error",
]
