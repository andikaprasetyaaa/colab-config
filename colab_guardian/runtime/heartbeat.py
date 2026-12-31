"""Background Runtime Heartbeat Watchdog & Session Lease Tracker.

Monitors VRAM, System RAM, Disk & /dev/shm continuously in a lightweight daemon thread,
updates `heartbeat.json` in persistent storage so a newly spawned runtime immediately
knows if the previous runtime died unexpectedly, and triggers proactive memory cleanup +
emergency checkpointing before Colab restarts the kernel.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..guards.disk_guard import DiskGuard
from ..guards.ram_guard import RAMGuard
from ..guards.shm_guard import ShmGuard
from ..guards.vram_guard import VRAMGuard
from ..notify.notifier import Notifier


class RuntimeHeartbeat:
    """Periodic telemetry watchdog + cross-runtime crash/lease detector."""

    def __init__(
        self,
        heartbeat_file: str | Path,
        session_id: str,
        vram_guard: VRAMGuard,
        ram_guard: RAMGuard,
        disk_guard: DiskGuard,
        shm_guard: ShmGuard,
        notifier: Optional[Notifier] = None,
        interval_sec: float = 20.0,
        emergency_save_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.heartbeat_file = Path(heartbeat_file)
        self.heartbeat_file.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.vram_guard = vram_guard
        self.ram_guard = ram_guard
        self.disk_guard = disk_guard
        self.shm_guard = shm_guard
        self.notifier = notifier
        self.interval_sec = max(1.0, float(interval_sec))
        self.emergency_save_cb = emergency_save_cb

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started_at = time.monotonic()
        self.beat_count = 0
        self.last_telemetry: Dict[str, Any] = {}

    def read_previous_lease(self) -> Optional[Dict[str, Any]]:
        """Read previous runtime's heartbeat lease to detect ungraceful disconnect/crash."""
        if not self.heartbeat_file.is_file():
            return None
        try:
            return json.loads(self.heartbeat_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    def beat_once(self, status: str = "running", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Collect all guard snapshots, trigger preventive cleanup if needed, and write lease atomically."""
        self.beat_count += 1

        def _on_ram_emergency(snap: Any) -> None:
            if self.notifier:
                self.notifier.notify(
                    "RAM_CRITICAL",
                    f"System RAM at {snap.utilization_ratio * 100:.1f}% ({snap.used_gb}/{snap.total_gb} GB). "
                    "Triggering cleanup + emergency checkpoint to avoid kernel restart.",
                    level="warning",
                    metadata=snap.to_dict(),
                )
            if self.emergency_save_cb:
                self.emergency_save_cb("ram_critical")

        def _on_vram_emergency(snap: Any) -> None:
            if self.notifier:
                self.notifier.notify(
                    "VRAM_CRITICAL",
                    f"GPU VRAM at {snap.utilization_ratio * 100:.1f}% ({snap.allocated_gb}/{snap.total_gb} GB). "
                    "Ran CUDA cache cleanup + emergency checkpoint.",
                    level="warning",
                    metadata=snap.to_dict(),
                )
            if self.emergency_save_cb:
                self.emergency_save_cb("vram_critical")

        vram = self.vram_guard.check_and_protect(emergency_callback=_on_vram_emergency)
        ram = self.ram_guard.check_and_protect(emergency_checkpoint_cb=_on_ram_emergency)
        disk = self.disk_guard.snapshot()
        if disk.status == "cleanup_needed":
            self.disk_guard.cleanup_safe_caches()
            disk = self.disk_guard.snapshot()
            if self.notifier:
                self.notifier.notify(
                    "DISK_CLEANUP",
                    f"Disk usage high ({disk.utilization_ratio * 100:.1f}%, {disk.free_gb} GB free). Cleaned safe caches.",
                    level="warning",
                    metadata=disk.to_dict(),
                )
        shm = self.shm_guard.snapshot()

        telemetry: Dict[str, Any] = {
            "session_id": self.session_id,
            "pid": os.getpid(),
            "status": status,
            "uptime_sec": round(time.monotonic() - self._started_at, 1),
            "beat_count": self.beat_count,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "vram": vram.to_dict(),
            "ram": ram.to_dict(),
            "disk": disk.to_dict(),
            "shm": shm.to_dict(),
        }
        if extra:
            telemetry["extra"] = extra

        self.last_telemetry = telemetry
        tmp = self.heartbeat_file.with_name(f".{self.heartbeat_file.name}.tmp_{os.getpid()}")
        try:
            tmp.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
            os.replace(tmp, self.heartbeat_file)
        except Exception:
            tmp.unlink(missing_ok=True)
        return telemetry

    def start(self) -> None:
        """Start the background daemon watchdog thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.beat_once(status="running")
        self._thread = threading.Thread(
            target=self._run_loop, name=f"cg-heartbeat-{self.session_id}", daemon=True
        )
        self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            try:
                self.beat_once(status="running")
            except Exception:
                continue

    def stop(self, final_status: str = "stopped_cleanly") -> None:
        """Stop the background watchdog and mark the lease cleanly terminated."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        try:
            self.beat_once(status=final_status)
        except Exception:
            pass
