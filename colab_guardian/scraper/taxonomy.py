"""Taxonomy of real-world Google Colab community problems and engineered solutions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ProblemCategory:
    """Represents a well-defined Google Colab problem reported by users."""

    id: str
    title: str
    severity: str  # critical | high | medium
    keywords: Tuple[str, ...]
    symptoms: Tuple[str, ...]
    root_cause: str
    guardian_module: str
    solution_summary: str
    actionable_steps: Tuple[str, ...] = field(default_factory=tuple)


PROBLEM_TAXONOMY: List[ProblemCategory] = [
    ProblemCategory(
        id="runtime_disconnect_timeout",
        title="Sudden Runtime Disconnects, Idle Timeouts & Lost Progress",
        severity="critical",
        keywords=(
            "disconnect",
            "disconnected",
            "timeout",
            "idle",
            "reconnecting",
            "1006",
            "websocket",
            "runtime died",
            "lost progress",
            "session expired",
            "background execution",
            "12 hours",
            "90 minutes",
        ),
        symptoms=(
            "Sessions drop abruptly after hours of training or data processing",
            "UI greys out or hangs indefinitely on 'Reconnecting...' / WebSocket error 1006",
            "Colab autosave only saves notebook code, wiping RAM variables and /content files",
        ),
        root_cause=(
            "Colab VMs are ephemeral with idle timeouts (30-90 min), maximum session lifetimes "
            "(~12h free / ~24h Pro), and fragile browser-to-backend WebSocket handshakes."
        ),
        guardian_module="colab_guardian.checkpoint.manager + colab_guardian.runtime.continuity",
        solution_summary=(
            "Periodic atomic SHA-256 checkpointing (step and time-based) + SIGTERM/SIGINT flush "
            "to persistent storage + Cross-Runtime Auto-Resume Engine that resumes execution "
            "from the exact last step, epoch, and dataloader cursor on a brand-new runtime."
        ),
        actionable_steps=(
            "Enable ColabGuardian with a checkpoint interval <= 5 minutes.",
            "Persist atomic state (model, optimizer, scheduler, RNG, cursor) to Drive/GCS/S3.",
            "Use the 1-cell bootstrap so any replacement runtime recovers automatically.",
        ),
    ),
    ProblemCategory(
        id="vram_oom_fragmentation",
        title="CUDA Out-Of-Memory (VRAM OOM), Fragmentation & Tensor Leaks",
        severity="critical",
        keywords=(
            "cuda out of memory",
            "cuda oom",
            "vram",
            "out of memory",
            "expandable_segments",
            "max_split_size_mb",
            "fragmentation",
            "gpu memory",
            "reserved in total",
            "cublas",
            "cudnn",
        ),
        symptoms=(
            "RuntimeError: CUDA out of memory even when free VRAM appears available (fragmentation)",
            "Batch sizes tuned for A100 immediately OOM on a standard T4 (15 GB VRAM)",
            "VRAM climbs continuously each epoch due to tensors retained without .detach()",
        ),
        root_cause=(
            "Fragmented CUDA allocator segments, TensorFlow greedy 100% VRAM pre-allocation, "
            "autograd graph retention, or static batch sizes unadapted to the allocated GPU."
        ),
        guardian_module="colab_guardian.guards.vram_guard",
        solution_summary=(
            "Automatically sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, enables TensorFlow "
            "memory growth, monitors VRAM in real time, detects autograd tensor leaks, and wraps "
            "steps in oom_safe_step() + DynamicBatchTuner (halving micro-batch size & doubling "
            "gradient accumulation on OOM without crashing or restarting the runtime)."
        ),
        actionable_steps=(
            "Call configure_cuda_allocator() before initializing heavy CUDA models.",
            "Wrap training steps with guardian.oom_safe_step() for automatic OOM backoff.",
            "Invoke vram_guard.cleanup() between training and evaluation phases.",
        ),
    ),
    ProblemCategory(
        id="system_ram_crash",
        title="System RAM Exhaustion ('Session Crashed After Using All Available RAM')",
        severity="critical",
        keywords=(
            "all available ram",
            "session crashed",
            "system ram",
            "oom killer",
            "kernelrestarter",
            "restarting kernel",
            "ram limit",
            "memory leak",
            "high-ram",
            "12gb",
            "12.7",
        ),
        symptoms=(
            "Popup: 'Your session crashed for an unknown reason / after using all available RAM'",
            "Silent kernel termination without a Python stack trace (Linux OOM killer)",
            "Large Pandas DataFrames, image lists, or tokenization exhaust the ~12.7 GiB RAM cap",
        ),
        root_cause=(
            "The Linux OOM killer abruptly kills the Python process once container cgroup RAM "
            "is breached, frequently misdiagnosed as a random network disconnect."
        ),
        guardian_module="colab_guardian.guards.ram_guard",
        solution_summary=(
            "Cgroup-aware RAM watchdog reads actual container limits in real time, runs Python GC "
            "+ glibc malloc_trim(0), triggers an emergency checkpoint before the OOM killer strikes, "
            "and provides Pandas/NumPy downcast_dataframe() utilities."
        ),
        actionable_steps=(
            "Enable RAMGuard with warning threshold 75% and emergency checkpoint threshold 86%.",
            "Use downcast_dataframe() and streaming chunks for large tabular/media datasets.",
        ),
    ),
    ProblemCategory(
        id="kernel_gpu_allocation",
        title="Kernel Selection Failures, GPU Quota Limits & Conflicting Notebook Metadata",
        severity="high",
        keywords=(
            "kernel",
            "no backend with gpu",
            "gpu limit",
            "usage limit",
            "cannot connect to gpu",
            "accelerator",
            "gpuclass",
            "gputype",
            "change runtime type",
            "found no nvidia driver",
            "assigning server",
            "tpu",
            "compute units",
            "quota",
        ),
        symptoms=(
            "'Cannot connect to GPU backend' / 'GPU usage limit reached'",
            "RuntimeError: Found no NVIDIA driver even when GPU appears selected",
            "Notebook hangs on 'Assigning server...' due to stale gpuClass/gpuType metadata",
        ),
        root_cause=(
            "Dynamic Colab GPU usage caps, regional capacity exhaustion, or stale .ipynb metadata "
            "pinning a hardware SKU unavailable to the current account or region."
        ),
        guardian_module="colab_guardian.kernel.selector + colab_guardian.kernel.notebook_meta",
        solution_summary=(
            "Audits and repairs .ipynb metadata (kernelspec, accelerator, gpuClass, gpuType), runs "
            "pre-flight CUDA driver smoke tests, executes a priority fallback chain "
            "(A100 -> L4 -> V100 -> T4 -> TPU -> CPU), and adapts precision & batch size dynamically."
        ),
        actionable_steps=(
            "Run `colab-guardian kernel repair-vscode notebook.ipynb` to strip conflicting GPU pins.",
            "Use KernelSelector.select_and_adapt() so workloads run smoothly across any GPU or CPU.",
            "Enable auto_unassign_on_finish to release GPU quota immediately when training finishes.",
        ),
    ),
    ProblemCategory(
        id="drive_mount_fuse_io",
        title="Google Drive Mount Drops, Errno 107 & Small-File I/O Bottlenecks",
        severity="high",
        keywords=(
            "transport endpoint",
            "errno 107",
            "drive.mount",
            "mount failed",
            "google drive",
            "drivefs",
            "credential propagation",
            "slow drive",
            "flush_and_unmount",
            "fuse",
            "input/output error",
        ),
        symptoms=(
            "OSError: [Errno 107] Transport endpoint is not connected during checkpoint writes",
            "Mount timeouts or 'Credential propagation was unsuccessful' failures",
            "Reading thousands of small files or pickles directly from /content/drive hangs or crawls",
        ),
        root_cause=(
            "Google Drive relies on a network FUSE layer sensitive to transient hiccups, high "
            "per-file network latency, and asynchronous write buffering."
        ),
        guardian_module="colab_guardian.storage.drive_resilience",
        solution_summary=(
            "Auto-detects Errno 107 / Errno 5 / ESTALE and retries force_remount=True with backoff; "
            "uses Local SSD Staging (/content/.cg_stage) for 10x+ faster dataset/pickle I/O and "
            "atomic temp-file + fsync + os.replace synchronization back to Drive."
        ),
        actionable_steps=(
            "Use guardian.stage_dataset() to copy & extract archives to local SSD before training.",
            "Write checkpoints to local SSD staging first, then sync atomically to Drive.",
        ),
    ),
    ProblemCategory(
        id="disk_space_exhaustion",
        title="Local VM Disk Exhaustion (/content & /tmp Full)",
        severity="high",
        keywords=(
            "disk full",
            "no space left on device",
            "errno 28",
            "disk space",
            "storage full",
            "huggingface cache",
            "disk limit",
            "out of disk",
        ),
        symptoms=(
            "OSError: [Errno 28] No space left on device when downloading models or datasets",
            "Unrotated checkpoints and caches fill the ~78-100 GB ephemeral VM partition",
        ),
        root_cause=(
            "Unbounded pip, HuggingFace Hub, Torch Hub, and /tmp caches combined with unpruned "
            "checkpoint artifacts consume all local disk space."
        ),
        guardian_module="colab_guardian.guards.disk_guard",
        solution_summary=(
            "Continuously monitors free disk space, automatically rotates checkpoints (keep last-N + "
            "best-K), and purges safe pip/temp caches once usage exceeds configured thresholds."
        ),
        actionable_steps=(
            "Enable DiskGuard with automatic cleanup at 85% utilization or < 5 GB free.",
            "Configure keep_last=2, keep_best=1 in AtomicCheckpointer.",
        ),
    ),
    ProblemCategory(
        id="pip_dependency_conflicts",
        title="Pip/NumPy/CUDA Dependency Conflicts & Slow Reinstalls After Every Restart",
        severity="high",
        keywords=(
            "pip install",
            "dependency conflict",
            "numpy",
            "pyarrow",
            "importerror",
            "modulenotfounderror",
            "incompatible",
            "version mismatch",
            "reinstall",
            "restart session",
            "binary incompatibility",
            "cuda version",
            "utf-8 locale",
            "ansi_x3.4-1968",
        ),
        symptoms=(
            "ImportError: numpy.core.multiarray failed or NumPy 2.x binary incompatibility",
            "Waiting 5-15 minutes to reinstall packages on every fresh runtime",
            "NotImplementedError: A UTF-8 locale is required. Got ANSI_X3.4-1968",
        ),
        root_cause=(
            "Colab periodically updates pre-installed Python/NumPy/CUDA stacks while ephemeral VMs "
            "discard installed packages on every restart."
        ),
        guardian_module="colab_guardian.env.dep_manager + colab_guardian.guards.output_guard",
        solution_summary=(
            "Drive Wheelhouse Cache stores .whl artifacts in Google Drive for multi-second reinstalls, "
            "auto-generates core package constraint pins (NumPy/Torch/TF), installs quietly (-q), "
            "and automatically patches Colab's ANSI_X3.4-1968 UTF-8 locale bug."
        ),
        actionable_steps=(
            "Use guardian.ensure_packages() backed by persistent wheelhouse storage in Drive.",
            "Call fix_colab_utf8_locale() (run automatically by ColabGuardian.quick_start()).",
        ),
    ),
    ProblemCategory(
        id="browser_freeze_output_flood",
        title="Browser Tab Freezes, Chrome Memory Saver & Cell Output Overload",
        severity="medium",
        keywords=(
            "browser freeze",
            "memory saver",
            "aw, snap",
            "tab freeze",
            "tab discarded",
            "output",
            "tqdm",
            "lag",
            "unresponsive",
            "page unresponsive",
            "chrome",
            "freeze",
        ),
        symptoms=(
            "Chrome tab lags, hangs, or crashes with 'Aw, Snap!' from massive cell logs / tqdm spam",
            "Chrome Memory Saver discards background Colab tabs, breaking the WebSocket connection",
        ),
        root_cause=(
            "Unbounded cell stdout bloats the browser DOM while aggressive browser tab-discard "
            "policies suspend unfocused Colab tabs."
        ),
        guardian_module="colab_guardian.guards.output_guard + browser_companion/",
        solution_summary=(
            "ThrottledCellLogger rate-limits cell stdout via a ring buffer while logging full output "
            "to persistent files; the compliant Browser Companion provides live status HUD, desktop/"
            "webhook alerts, and Chrome Memory Saver exemption guidance."
        ),
        actionable_steps=(
            "Log training progress through guardian.logger.log() instead of raw print() every step.",
            "Whitelist https://colab.research.google.com in Chrome Settings -> Performance -> Memory Saver.",
        ),
    ),
    ProblemCategory(
        id="dev_shm_dataloader",
        title="Shared Memory (/dev/shm) Exhaustion & PyTorch DataLoader Deadlocks",
        severity="medium",
        keywords=(
            "dev/shm",
            "shared memory",
            "bus error",
            "num_workers",
            "dataloader",
            "multiprocessing",
            "broken pipe",
            "worker exited unexpectedly",
        ),
        symptoms=(
            "RuntimeError: DataLoader worker killed by signal: Bus error",
            "Training deadlocks when forked multiprocessing workers interact with CUDA",
        ),
        root_cause=(
            "Colab containers provide limited /dev/shm capacity and few CPU cores (2 cores on free "
            "tier), causing high num_workers settings to exhaust shared memory rapidly."
        ),
        guardian_module="colab_guardian.guards.shm_guard",
        solution_summary=(
            "ShmGuard inspects /dev/shm free capacity and CPU core count to compute safe "
            "DataLoader kwargs (num_workers, pin_memory, persistent_workers)."
        ),
        actionable_steps=(
            "Unpack **guardian.recommended_dataloader_kwargs() into torch.utils.data.DataLoader.",
        ),
    ),
    ProblemCategory(
        id="vscode_colab_integration",
        title="VS Code Colab Extension Friction (Proxy, Blocking Widgets, Orphaned Servers)",
        severity="medium",
        keywords=(
            "vscode",
            "vs code",
            "colab-vscode",
            "extension",
            "files.upload",
            "proxy",
            "cors",
            "oauth",
            "sign in",
            "orphaned",
            "remove server",
        ),
        symptoms=(
            "Blocking browser widgets (files.upload, OAuth popups) freeze remote VS Code kernels",
            "Local laptop paths vs remote /content paths mismatch causing FileNotFoundError",
            "Remote Colab servers stay alive burning Compute Units after switching kernels",
        ),
        root_cause=(
            "Remote execution in VS Code does not render Colab web DOM widgets and operates on an "
            "isolated remote filesystem."
        ),
        guardian_module="colab_guardian.env.path_bridge + colab_guardian.kernel.selector",
        solution_summary=(
            "PathBridge auto-detects Colab Web vs VS Code Colab vs Kaggle vs Local, avoids blocking "
            "browser widgets in headless IDEs, resolves paths consistently, and sanitizes .ipynb "
            "metadata for VS Code."
        ),
        actionable_steps=(
            "Use guardian.paths.resolve() instead of hardcoded local machine paths.",
            "Run `colab-guardian kernel repair-vscode notebook.ipynb` if VS Code hangs assigning servers.",
        ),
    ),
    ProblemCategory(
        id="auth_secrets_permissions",
        title="Expired Auth Tokens, Lost Secrets & Third-Party Cookie Blocks",
        severity="medium",
        keywords=(
            "cookie",
            "third-party",
            "userdata",
            "secret",
            "api key",
            "403",
            "401",
            "unauthorized",
            "credential",
            "permission denied",
            "authentication",
        ),
        symptoms=(
            "Drive mount or TensorBoard fails with 403 when browser blocks third-party cookies",
            "API keys (HuggingFace, W&B, Telegram, Discord) vanish across runtimes or leak in logs",
        ),
        root_cause=(
            "Session auth relies on browser cookies and ephemeral environment variables that reset "
            "whenever VMs recycle; google.colab.userdata is unavailable in some IDE contexts."
        ),
        guardian_module="colab_guardian.env.secrets",
        solution_summary=(
            "SecretVault resolves secrets in priority order (google.colab.userdata -> OS env -> "
            "persistent .env file) and automatically redacts all registered secrets from logs/alerts."
        ),
        actionable_steps=(
            "Store tokens in Colab Secrets or a private .env inside persistent storage.",
            "Load tokens via guardian.secrets.get() so they are automatically redacted in logs.",
        ),
    ),
    ProblemCategory(
        id="checkpoint_corruption_sync",
        title="Corrupted / Half-Written Checkpoints on Mid-Save Disconnect",
        severity="high",
        keywords=(
            "corrupt",
            "corrupted",
            "truncated",
            "unexpected eof",
            "pickle",
            "unpicklingerror",
            "half-written",
            "checkpoint failed",
            "cannot load",
            "zipfile",
        ),
        symptoms=(
            "RuntimeError: PytorchStreamReader failed reading zip archive / Unexpected EOF",
            "Latest checkpoint becomes unreadable because VM terminated mid-write to Drive",
        ),
        root_cause=(
            "Overwriting a single checkpoint path directly over FUSE leaves a truncated file if "
            "the VM disconnects before flush completes."
        ),
        guardian_module="colab_guardian.checkpoint.manager",
        solution_summary=(
            "Atomic local temp-file writes + fsync + SHA-256 checksum manifest + multi-slot "
            "rollback: if the newest checkpoint fails checksum or deserialization, automatically "
            "falls back to the previous verified checkpoint."
        ),
        actionable_steps=(
            "Always persist via guardian.save_checkpoint() and restore via guardian.resume_or_init().",
        ),
    ),
]


def get_taxonomy_by_id() -> Dict[str, ProblemCategory]:
    """Return mapping from category id to ProblemCategory."""
    return {item.id: item for item in PROBLEM_TAXONOMY}


def classify_text(text: str) -> List[str]:
    """Classify a user complaint / issue text into one or more problem category IDs."""
    lowered = text.lower()
    matched: List[str] = []
    for cat in PROBLEM_TAXONOMY:
        if any(kw in lowered for kw in cat.keywords):
            matched.append(cat.id)
    return matched or ["uncategorized_general"]
