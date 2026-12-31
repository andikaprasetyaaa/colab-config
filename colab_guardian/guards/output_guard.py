"""Cell Output Guard (anti-browser DOM freeze) & Colab UTF-8 Locale Fix.

Solves two real top GitHub/Reddit issues:
  1. Browser tab freeze / Chrome 'Aw, Snap!' from printing thousands of lines to Colab DOM.
  2. `NotImplementedError: A UTF-8 locale is required. Got ANSI_X3.4-1968` (colabtools#3409).
"""

from __future__ import annotations

import locale
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Optional


def fix_colab_utf8_locale() -> bool:
    """Fix Colab's notorious `ANSI_X3.4-1968` locale error without breaking non-Colab platforms."""
    os.environ.setdefault("LC_ALL", "en_US.UTF-8")
    os.environ.setdefault("LANG", "en_US.UTF-8")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        pref = locale.getpreferredencoding(False)
        if pref.upper() not in ("UTF-8", "UTF8"):
            # Safe patch commonly needed inside Colab notebooks after CUDA/PyTorch installs
            if Path("/content").exists():
                locale.getpreferredencoding = lambda do_setlocale=True: "UTF-8"  # type: ignore[assignment]
                return True
        return True
    except Exception:
        return False


class ThrottledCellLogger:
    """Rate-limited ring-buffer logger that keeps Colab DOM light while saving full logs to disk."""

    def __init__(
        self,
        log_file: Optional[str | Path] = None,
        max_cell_lines: int = 200,
        min_interval_sec: float = 0.5,
        use_ipython_clear: bool = False,
    ) -> None:
        self.log_file = Path(log_file) if log_file else None
        self.max_cell_lines = max(10, int(max_cell_lines))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.use_ipython_clear = use_ipython_clear
        self._buffer: Deque[str] = deque(maxlen=self.max_cell_lines)
        self._last_emit = 0.0
        self.total_logged = 0
        self.total_emitted = 0

    def log(self, message: str, force_display: bool = False) -> bool:
        """Write full message to persistent log file and rate-limit stdout output."""
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        self.total_logged += 1
        self._buffer.append(line)

        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

        now = time.monotonic()
        if not force_display and (now - self._last_emit) < self.min_interval_sec:
            return False

        self._last_emit = now
        self.total_emitted += 1
        if self.use_ipython_clear:
            try:
                from IPython.display import clear_output  # type: ignore

                clear_output(wait=True)
                print("\n".join(self._buffer))
                return True
            except Exception:
                pass
        print(line, flush=True)
        return True

    def recent_lines(self) -> list[str]:
        return list(self._buffer)
