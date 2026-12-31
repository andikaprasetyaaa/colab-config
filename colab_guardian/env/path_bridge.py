"""Environment detection & unified path bridge across Colab Web, VS Code Colab, Kaggle & Local."""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class RuntimeEnvironment:
    """Snapshot describing where the current Python kernel is running."""

    kind: str  # colab_web | colab_vscode | kaggle | local
    is_colab: bool
    is_headless_ide: bool
    os_name: str
    python_version: str
    hostname: str
    supports_browser_widgets: bool
    default_work_dir: Path
    default_persistent_dir: Path


class PathBridge:
    """Resolves persistent and fast-SSD paths seamlessly across runtimes.

    Fixes two major netizen complaints:
      - VS Code Colab extension path mismatch (local paths vs remote `/content`)
      - Calling blocking browser widgets (`files.upload`, interactive OAuth) in VS Code/headless
    """

    def __init__(
        self,
        project_name: str = "default_colab_project",
        persistent_override: Optional[str | Path] = None,
        work_override: Optional[str | Path] = None,
        drive_mount_point: str = "/content/drive",
        drive_subdir: str = "MyDrive/ColabGuardian",
    ) -> None:
        self.project_name = self._sanitize_name(project_name)
        self.drive_mount_point = Path(drive_mount_point)
        self.drive_subdir = drive_subdir
        self.env = self.detect_environment(
            project_name=self.project_name,
            drive_mount_point=self.drive_mount_point,
            drive_subdir=self.drive_subdir,
        )
        self._persistent_override = Path(persistent_override) if persistent_override else None
        self._work_override = Path(work_override) if work_override else None

    @staticmethod
    def _sanitize_name(name: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
        return cleaned or "default_project"

    @classmethod
    def detect_environment(
        cls,
        project_name: str = "default_project",
        drive_mount_point: Path = Path("/content/drive"),
        drive_subdir: str = "MyDrive/ColabGuardian",
    ) -> RuntimeEnvironment:
        in_colab = (
            "google.colab" in sys.modules
            or os.environ.get("COLAB_RELEASE_TAG") is not None
            or os.environ.get("COLAB_GPU") is not None
            or Path("/content").exists()
        )
        in_vscode = any(
            os.environ.get(k)
            for k in ("VSCODE_PID", "VSCODE_IPC_HOOK_CLI", "VSCODE_CWD", "TERM_PROGRAM")
            if k != "TERM_PROGRAM" or os.environ.get("TERM_PROGRAM") == "vscode"
        )
        in_kaggle = (
            os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None
            or Path("/kaggle/working").exists()
        )

        if in_colab and in_vscode:
            kind = "colab_vscode"
            work_dir = Path("/content") / ".cg_work" / project_name
            persistent_dir = drive_mount_point / drive_subdir / project_name
            supports_widgets = False  # Avoid blocking UI prompts in VS Code remote kernel!
        elif in_colab:
            kind = "colab_web"
            work_dir = Path("/content") / ".cg_work" / project_name
            persistent_dir = drive_mount_point / drive_subdir / project_name
            supports_widgets = True
        elif in_kaggle:
            kind = "kaggle"
            work_dir = Path("/kaggle/temp") / project_name
            persistent_dir = Path("/kaggle/working") / "ColabGuardian" / project_name
            supports_widgets = False
        else:
            kind = "local"
            base = Path.cwd() / ".colab_guardian_data" / project_name
            work_dir = base / "staging"
            persistent_dir = base / "persistent"
            supports_widgets = False

        return RuntimeEnvironment(
            kind=kind,
            is_colab=in_colab,
            is_headless_ide=in_vscode or not supports_widgets,
            os_name=platform.system(),
            python_version=platform.python_version(),
            hostname=platform.node(),
            supports_browser_widgets=supports_widgets,
            default_work_dir=work_dir,
            default_persistent_dir=persistent_dir,
        )

    @property
    def work_dir(self) -> Path:
        """Fast local ephemeral workspace (SSD on Colab `/content`)."""
        target = self._work_override or self.env.default_work_dir
        target.mkdir(parents=True, exist_ok=True)
        return target

    @property
    def persistent_dir(self) -> Path:
        """Durable storage directory (Google Drive on Colab, or custom persistent dir)."""
        if self._persistent_override:
            target = self._persistent_override
        elif self.env.is_colab and not (self.drive_mount_point / "MyDrive").exists():
            # Fallback safely to local content directory until Drive is mounted
            target = Path("/content/.cg_persistent_fallback") / self.project_name
        else:
            target = self.env.default_persistent_dir
        target.mkdir(parents=True, exist_ok=True)
        return target

    @property
    def checkpoint_dir(self) -> Path:
        p = self.persistent_dir / "checkpoints"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def wheelhouse_dir(self) -> Path:
        p = self.persistent_dir / "wheelhouse"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def logs_dir(self) -> Path:
        p = self.persistent_dir / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolve(self, *parts: str, persistent: bool = False) -> Path:
        """Resolve a subpath under either fast local SSD or persistent storage."""
        base = self.persistent_dir if persistent else self.work_dir
        return base.joinpath(*parts)
