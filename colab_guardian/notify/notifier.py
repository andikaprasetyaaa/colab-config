"""Multi-channel notification & structured event log for runtime lifecycle events."""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import NotifyConfig
from ..env.secrets import SecretVault


class Notifier:
    """Sends real-time alerts (Discord, Telegram, generic Webhook) & writes JSONL audit logs."""

    def __init__(
        self,
        config: NotifyConfig,
        log_path: Optional[str | Path] = None,
        secret_vault: Optional[SecretVault] = None,
    ) -> None:
        self.config = config
        self.log_path = Path(log_path) if log_path else None
        self.secret_vault = secret_vault or SecretVault()
        self._last_sent_by_event: Dict[str, float] = {}

        if self.config.discord_webhook_url:
            self.secret_vault.register_secret_value(self.config.discord_webhook_url)
        if self.config.telegram_bot_token:
            self.secret_vault.register_secret_value(self.config.telegram_bot_token)
        if self.config.generic_webhook_url:
            self.secret_vault.register_secret_value(self.config.generic_webhook_url)

    def notify(
        self,
        event: str,
        message: str,
        level: str = "info",
        metadata: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Emit an event to local JSONL log and configured remote webhooks."""
        safe_message = self.secret_vault.redact(message)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "level": level,
            "message": safe_message,
            "metadata": metadata or {},
        }

        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        if not self.config.enabled:
            return {"logged": True, "dispatched": []}

        now = time.monotonic()
        last = self._last_sent_by_event.get(event, 0.0)
        if not force and (now - last) < self.config.min_alert_interval_sec:
            return {"logged": True, "dispatched": [], "throttled": True}
        self._last_sent_by_event[event] = now

        dispatched = []
        if self.config.discord_webhook_url:
            if self._post_json(
                self.config.discord_webhook_url,
                {"content": f"**[ColabGuardian | {level.upper()} | {event}]** {safe_message}"},
            ):
                dispatched.append("discord")

        if self.config.telegram_bot_token and self.config.telegram_chat_id:
            tg_url = (
                f"https://api.telegram.org/bot{self.config.telegram_bot_token}/sendMessage"
            )
            if self._post_json(
                tg_url,
                {
                    "chat_id": self.config.telegram_chat_id,
                    "text": f"[ColabGuardian | {level.upper()} | {event}]\n{safe_message}",
                },
            ):
                dispatched.append("telegram")

        if self.config.generic_webhook_url:
            if self._post_json(self.config.generic_webhook_url, record):
                dispatched.append("webhook")

        return {"logged": True, "dispatched": dispatched}

    @staticmethod
    def _post_json(url: str, payload: Dict[str, Any], timeout: int = 8) -> bool:
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "ColabGuardian/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False
