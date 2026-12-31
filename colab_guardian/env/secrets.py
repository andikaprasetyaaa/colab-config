"""Unified SecretVault (Colab userdata -> OS env -> .env) with automatic log redaction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Set


class SecretVault:
    """Loads secrets safely across runtimes and ensures they never leak into logs."""

    def __init__(self, dotenv_paths: Optional[Iterable[str | Path]] = None) -> None:
        self._dotenv_cache: Dict[str, str] = {}
        self._known_secret_values: Set[str] = set()
        if dotenv_paths:
            for p in dotenv_paths:
                self.load_dotenv(p)

    def load_dotenv(self, path: str | Path) -> int:
        """Parse a simple KEY=VALUE .env file without external packages."""
        file_path = Path(path)
        if not file_path.is_file():
            return 0
        loaded = 0
        for raw_line in file_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                self._dotenv_cache[key] = val
                if len(val) >= 6:
                    self._known_secret_values.add(val)
                loaded += 1
        return loaded

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Resolve secret priority: 1) google.colab.userdata, 2) os.environ, 3) .env file."""
        # 1. Google Colab Secrets (non-fatal if unavailable or in headless/VS Code mode)
        try:
            from google.colab import userdata  # type: ignore

            val = userdata.get(key)
            if val:
                if len(str(val)) >= 6:
                    self._known_secret_values.add(str(val))
                return str(val)
        except Exception:
            pass

        # 2. Process environment variables
        env_val = os.environ.get(key)
        if env_val:
            if len(env_val) >= 6:
                self._known_secret_values.add(env_val)
            return env_val

        # 3. Loaded .env file
        if key in self._dotenv_cache:
            return self._dotenv_cache[key]

        return default

    def register_secret_value(self, value: Optional[str]) -> None:
        if value and len(value) >= 6:
            self._known_secret_values.add(value)

    def redact(self, text: str) -> str:
        """Mask any registered secret values before printing or writing logs."""
        redacted = text
        for secret in sorted(self._known_secret_values, key=len, reverse=True):
            if secret in redacted:
                redacted = redacted.replace(secret, "***REDACTED***")
        return redacted
