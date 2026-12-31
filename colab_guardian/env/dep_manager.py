"""Fast Drive Wheelhouse Cache & Pip Dependency Conflict Guard for Google Colab.

Solves two top netizen headaches:
  1. Reinstalling heavy packages takes 5-15 minutes every time a Colab runtime restarts.
  2. Running `pip install` blindly upgrades/downgrades pre-installed `numpy` or `torch`,
     triggering binary incompatibility crashes (`numpy.core.multiarray failed to import`).
"""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


@dataclass
class DependencyAuditReport:
    """Result of auditing core Colab packages for risky conflicts."""

    installed_versions: Dict[str, Optional[str]]
    warnings: List[str] = field(default_factory=list)
    needs_restart: bool = False


class DependencyManager:
    """Manages fast wheelhouse-cached installs and protects core Colab binaries."""

    PROTECTED_CORE = ("numpy", "torch", "torchvision", "torchaudio", "tensorflow", "jax")

    def __init__(self, wheelhouse_dir: str | Path, quiet: bool = True) -> None:
        self.wheelhouse_dir = Path(wheelhouse_dir)
        self.wheelhouse_dir.mkdir(parents=True, exist_ok=True)
        self.quiet = quiet

    @staticmethod
    def get_installed_version(package_name: str) -> Optional[str]:
        try:
            return importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def audit_core_environment(self) -> DependencyAuditReport:
        """Inspect versions of sensitive binary packages (NumPy, PyTorch, TensorFlow)."""
        versions = {pkg: self.get_installed_version(pkg) for pkg in self.PROTECTED_CORE}
        warnings: List[str] = []

        np_ver = versions.get("numpy")
        tf_ver = versions.get("tensorflow")
        if np_ver and np_ver.startswith("2.") and tf_ver and tf_ver.startswith("2.1"):
            warnings.append(
                f"Detected numpy={np_ver} alongside tensorflow={tf_ver}; "
                "older TF builds may fail with numpy>=2.0. Pin 'numpy<2.0' if ImportError occurs."
            )

        torch_ver = versions.get("torch")
        if torch_ver:
            try:
                import torch  # type: ignore

                if not torch.cuda.is_available() and "+cu" in torch_ver:
                    warnings.append(
                        f"PyTorch CUDA build ({torch_ver}) installed, but CUDA GPU is not active in this runtime."
                    )
            except Exception as exc:
                warnings.append(f"PyTorch import check failed: {exc}")

        return DependencyAuditReport(installed_versions=versions, warnings=warnings)

    def write_constraint_file(self, preserve_core: bool = True) -> Path:
        """Create a pip constraints file pinning currently working core binary versions."""
        constraint_file = self.wheelhouse_dir / "colab_core_constraints.txt"
        lines: List[str] = []
        if preserve_core:
            for pkg in self.PROTECTED_CORE:
                ver = self.get_installed_version(pkg)
                if ver:
                    # Strip local CUDA suffix like +cu121 for pip compatibility
                    base_ver = ver.split("+")[0]
                    lines.append(f"{pkg}=={base_ver}")
        constraint_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return constraint_file

    def build_install_command(
        self,
        packages: Sequence[str],
        preserve_core: bool = True,
        offline_first: bool = True,
    ) -> List[str]:
        """Build a safe, quiet pip command backed by the persistent wheelhouse."""
        cmd = [sys.executable, "-m", "pip", "install"]
        if self.quiet:
            cmd.append("-q")
        cmd.extend(["--find-links", str(self.wheelhouse_dir)])
        if offline_first and any(self.wheelhouse_dir.glob("*.whl")):
            cmd.append("--prefer-binary")
        if preserve_core:
            cfile = self.write_constraint_file(preserve_core=True)
            if cfile.read_text(encoding="utf-8").strip():
                cmd.extend(["-c", str(cfile)])
        cmd.extend(packages)
        return cmd

    def warm_wheelhouse(self, packages: Sequence[str]) -> bool:
        """Pre-download wheels into persistent Drive wheelhouse for fast future resumes."""
        if not packages:
            return True
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "-d",
            str(self.wheelhouse_dir),
            "--only-binary=:all:",
        ]
        if self.quiet:
            cmd.append("-q")
        cmd.extend(packages)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode == 0

    def ensure_packages(
        self,
        packages: Sequence[str],
        preserve_core: bool = True,
        warm_cache_on_miss: bool = False,
        dry_run: bool = False,
    ) -> Dict[str, object]:
        """Install missing packages quickly while protecting core Colab packages."""
        missing: List[str] = []
        for spec in packages:
            pkg_name = (
                spec.split("==")[0]
                .split(">=")[0]
                .split("<=")[0]
                .split("~=")[0]
                .split("<")[0]
                .split(">")[0]
                .split("[")[0]
                .strip()
            )
            if self.get_installed_version(pkg_name) is None:
                missing.append(spec)

        if not missing:
            return {"status": "already_satisfied", "installed": [], "command": []}

        cmd = self.build_install_command(missing, preserve_core=preserve_core)
        if dry_run:
            return {"status": "dry_run", "installed": missing, "command": cmd}

        if warm_cache_on_miss:
            self.warm_wheelhouse(missing)

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and preserve_core:
            # Retry without strict core constraints if user explicitly needs a newer dep
            fallback_cmd = self.build_install_command(missing, preserve_core=False)
            proc = subprocess.run(fallback_cmd, capture_output=True, text=True)
            cmd = fallback_cmd

        return {
            "status": "ok" if proc.returncode == 0 else "error",
            "installed": missing if proc.returncode == 0 else [],
            "command": cmd,
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
        }
