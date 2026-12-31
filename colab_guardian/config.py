"""Central typed configuration for ColabGuardian."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class KernelConfig:
    """Preferred hardware accelerator & fallback policy."""

    priority_order: List[str] = field(
        default_factory=lambda: ["A100", "L4", "V100", "T4", "TPU", "CPU"]
    )
    allow_cpu_fallback: bool = True
    auto_adapt_batch_size: bool = True
    auto_adapt_precision: bool = True
    base_batch_size: int = 32
    base_vram_gb: float = 15.0  # T4 reference
    auto_unassign_on_finish: bool = False  # Opt-in to save Colab GPU quota


@dataclass
class GuardConfig:
    """Safety thresholds for VRAM, System RAM, Disk, /dev/shm, and Cell Output."""

    # VRAM guard
    vram_warn_ratio: float = 0.80
    vram_critical_ratio: float = 0.90
    min_micro_batch_size: int = 1
    configure_cuda_alloc_conf: bool = True
    cuda_alloc_conf: str = "expandable_segments:True"
    enable_tf_memory_growth: bool = True

    # System RAM guard
    ram_warn_ratio: float = 0.75
    ram_critical_ratio: float = 0.88
    ram_emergency_checkpoint_ratio: float = 0.86

    # Disk guard
    disk_warn_ratio: float = 0.80
    disk_cleanup_ratio: float = 0.85
    disk_min_free_gb: float = 5.0

    # Shared memory (/dev/shm) & DataLoader
    shm_min_free_mb: float = 256.0
    max_dataloader_workers: int = 2

    # Cell output anti-DOM-freeze
    max_cell_lines: int = 200
    min_log_interval_sec: float = 0.5


@dataclass
class CheckpointConfig:
    """Atomic checkpointing, SHA-256 verification & rotation settings."""

    save_every_steps: int = 100
    save_every_seconds: float = 300.0  # 5 minutes default
    keep_last: int = 2
    keep_best: int = 1
    verify_sha256: bool = True
    atomic_sync_to_drive: bool = True
    register_signal_handlers: bool = True
    metric_name: str = "loss"
    metric_mode: str = "min"  # "min" or "max"


@dataclass
class DriveConfig:
    """Google Drive mount resilience & Local SSD staging settings."""

    mount_point: str = "/content/drive"
    drive_subdir: str = "MyDrive/ColabGuardian"
    local_staging_dir: str = "/content/.cg_stage"
    auto_mount: bool = True
    remount_retries: int = 3
    remount_backoff_sec: float = 3.0


@dataclass
class NotifyConfig:
    """Webhook / Telegram / Discord alert channels."""

    discord_webhook_url: Optional[str] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    generic_webhook_url: Optional[str] = None
    min_alert_interval_sec: float = 15.0
    enabled: bool = True


@dataclass
class GuardianConfig:
    """Master configuration object for a ColabGuardian-managed project."""

    project_name: str = "default_colab_project"
    run_id: Optional[str] = None
    workspace_dir: Optional[str] = None
    persistent_dir: Optional[str] = None
    heartbeat_interval_sec: float = 20.0
    enable_watchdog_thread: bool = True
    kernel: KernelConfig = field(default_factory=KernelConfig)
    guards: GuardConfig = field(default_factory=GuardConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    drive: DriveConfig = field(default_factory=DriveConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "GuardianConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuardianConfig":
        return cls(
            project_name=data.get("project_name", "default_colab_project"),
            run_id=data.get("run_id"),
            workspace_dir=data.get("workspace_dir"),
            persistent_dir=data.get("persistent_dir"),
            heartbeat_interval_sec=float(data.get("heartbeat_interval_sec", 20.0)),
            enable_watchdog_thread=bool(data.get("enable_watchdog_thread", True)),
            kernel=KernelConfig(**(data.get("kernel") or {})),
            guards=GuardConfig(**(data.get("guards") or {})),
            checkpoint=CheckpointConfig(**(data.get("checkpoint") or {})),
            drive=DriveConfig(**(data.get("drive") or {})),
            notify=NotifyConfig(**(data.get("notify") or {})),
        )

    @classmethod
    def from_env(cls, project_name: str = "default_colab_project") -> "GuardianConfig":
        """Build configuration applying optional COLAB_GUARDIAN_* environment overrides."""
        cfg = cls(project_name=os.environ.get("COLAB_GUARDIAN_PROJECT", project_name))
        if os.environ.get("COLAB_GUARDIAN_PERSISTENT_DIR"):
            cfg.persistent_dir = os.environ["COLAB_GUARDIAN_PERSISTENT_DIR"]
        if os.environ.get("COLAB_GUARDIAN_DISCORD_WEBHOOK"):
            cfg.notify.discord_webhook_url = os.environ["COLAB_GUARDIAN_DISCORD_WEBHOOK"]
        if os.environ.get("COLAB_GUARDIAN_TELEGRAM_TOKEN"):
            cfg.notify.telegram_bot_token = os.environ["COLAB_GUARDIAN_TELEGRAM_TOKEN"]
        if os.environ.get("COLAB_GUARDIAN_TELEGRAM_CHAT_ID"):
            cfg.notify.telegram_chat_id = os.environ["COLAB_GUARDIAN_TELEGRAM_CHAT_ID"]
        if os.environ.get("COLAB_GUARDIAN_WEBHOOK_URL"):
            cfg.notify.generic_webhook_url = os.environ["COLAB_GUARDIAN_WEBHOOK_URL"]
        return cfg
