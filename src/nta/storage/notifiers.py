"""
src/nta/storage/notifiers.py
----------------------------
Pluggable notification handlers for the NTA Alert Manager.

Supports:
1. ConsoleNotifier: Immediate formatted logging to stdout/terminal (enabled by default).
2. EmailNotifier: Standard-library SMTP notification with STARTTLS encryption.
3. TelegramNotifier: Standard-library HTTPS notification to Telegram Bot API.

Security Note:
-------------
Sensitive credentials (SMTP password and Telegram bot token) are fetched exclusively
from environment variables (`NTA_SMTP_PASSWORD`, `NTA_TELEGRAM_BOT_TOKEN`) and must
NEVER be hardcoded in configuration files.
"""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from email.message import EmailMessage
from typing import Any, Dict, Optional

from nta.logger import get_logger

logger = get_logger("nta.storage.notifiers")

SEVERITY_ORDER: Dict[str, int] = {
    "BENIGN": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


class BaseNotifier(ABC):
    """Abstract base class for all security alert notification channels."""

    @abstractmethod
    def notify(self, alert: Dict[str, Any]) -> bool:
        """
        Deliver an alert notification.

        Args:
            alert: Normalized alert record dictionary.

        Returns:
            True if notification succeeded; False otherwise.
        """
        pass


class ConsoleNotifier(BaseNotifier):
    """
    Console / stdout alert notifier printing clean single-line threat alerts.
    """

    def __init__(self, min_severity: str = "LOW") -> None:
        """
        Initialize the console notifier.

        Args:
            min_severity: Minimum severity required to print ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
        """
        self.min_severity = min_severity.upper()

    def notify(self, alert: Dict[str, Any]) -> bool:
        """Print formatted alert message to console logger."""
        sev = str(alert.get("severity", "LOW")).upper()
        if SEVERITY_ORDER.get(sev, 0) < SEVERITY_ORDER.get(self.min_severity, 1):
            return False

        verdict = alert.get("verdict", "UNKNOWN")
        src_ip = alert.get("src_ip", "N/A")
        dst_ip = alert.get("dst_ip", "N/A")
        dst_port = alert.get("dst_port", "")
        dst_str = f"{dst_ip}:{dst_port}" if dst_port else str(dst_ip)
        conf = float(alert.get("confidence", 0.0))
        count = int(alert.get("occurrence_count", 1))

        sources = alert.get("sources_triggered", [])
        sources_str = ",".join(sources) if isinstance(sources, list) else str(sources)

        alert_line = (
            f"[{sev}] {verdict} | {src_ip} -> {dst_str} | "
            f"conf={conf:.4f} | count={count} | sources={sources_str}"
        )
        logger.warning("ALERT DISPATCH: %s", alert_line)
        return True


class EmailNotifier(BaseNotifier):
    """
    Standard-library SMTP email notification channel with STARTTLS support.
    """

    def __init__(
        self,
        smtp_host: str = "",
        smtp_port: int = 587,
        smtp_from: str = "",
        smtp_to: str = "",
        password_env: str = "NTA_SMTP_PASSWORD",
        enabled: bool = False,
    ) -> None:
        """
        Initialize email notifier.

        Args:
            smtp_host: SMTP server hostname.
            smtp_port: SMTP port (default: 587 for STARTTLS).
            smtp_from: Sender email address.
            smtp_to: Recipient email address.
            password_env: Environment variable holding the SMTP password.
            enabled: Boolean flag activating email delivery.
        """
        self.smtp_host = smtp_host.strip()
        self.smtp_port = int(smtp_port)
        self.smtp_from = smtp_from.strip()
        self.smtp_to = smtp_to.strip()
        self.password_env = password_env
        self.enabled = bool(enabled)

    def notify(self, alert: Dict[str, Any]) -> bool:
        """Send formatted email alert if enabled and configured."""
        if not self.enabled:
            return False

        if not (self.smtp_host and self.smtp_from and self.smtp_to):
            logger.debug("EmailNotifier enabled but SMTP host/from/to is unconfigured.")
            return False

        password = os.environ.get(self.password_env, "").strip()
        if not password:
            logger.debug("EmailNotifier missing password in environment variable '%s'.", self.password_env)
            return False

        try:
            sev = alert.get("severity", "MEDIUM")
            verdict = alert.get("verdict", "SECURITY_ALERT")
            src_ip = alert.get("src_ip", "Unknown")

            msg = EmailMessage()
            msg["Subject"] = f"[NTA Security Alert] [{sev}] {verdict} from {src_ip}"
            msg["From"] = self.smtp_from
            msg["To"] = self.smtp_to

            body = (
                f"NTA Intrusion Detection System Alert\n"
                f"====================================\n"
                f"Verdict          : {verdict}\n"
                f"Severity         : {sev}\n"
                f"Confidence       : {float(alert.get('confidence', 0.0)):.4f}\n"
                f"Source Host      : {src_ip}\n"
                f"Destination Host : {alert.get('dst_ip', '')}:{alert.get('dst_port', '')}\n"
                f"Occurrence Count : {alert.get('occurrence_count', 1)}\n"
                f"First Seen       : {alert.get('first_seen', '')}\n"
                f"Last Seen        : {alert.get('last_seen', '')}\n"
                f"Diagnostic Reason: {alert.get('reason', '')}\n"
                f"Trigger Sources  : {alert.get('sources_triggered', '')}\n"
            )
            msg.set_content(body)

            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=5.0) as server:
                server.starttls()
                server.login(self.smtp_from, password)
                server.send_message(msg)

            logger.info("Dispatched email alert to %s", self.smtp_to)
            return True

        except Exception as exc:
            logger.warning("EmailNotifier failed to deliver alert: %s", exc)
            return False


class TelegramNotifier(BaseNotifier):
    """
    Standard-library Telegram Bot API notification channel via HTTPS.
    """

    def __init__(
        self,
        chat_id: str = "",
        token_env: str = "NTA_TELEGRAM_BOT_TOKEN",
        enabled: bool = False,
    ) -> None:
        """
        Initialize Telegram notifier.

        Args:
            chat_id: Target Telegram chat or channel identifier.
            token_env: Environment variable holding the Telegram Bot API token.
            enabled: Boolean flag activating Telegram delivery.
        """
        self.chat_id = str(chat_id).strip()
        self.token_env = token_env
        self.enabled = bool(enabled)

    def notify(self, alert: Dict[str, Any]) -> bool:
        """Post formatted alert message to Telegram bot endpoint."""
        if not self.enabled:
            return False

        if not self.chat_id:
            logger.debug("TelegramNotifier enabled but chat_id is missing.")
            return False

        token = os.environ.get(self.token_env, "").strip()
        if not token:
            logger.debug("TelegramNotifier missing bot token in environment variable '%s'.", self.token_env)
            return False

        try:
            sev = alert.get("severity", "MEDIUM")
            verdict = alert.get("verdict", "SECURITY_ALERT")
            src_ip = alert.get("src_ip", "Unknown")
            dst_ip = alert.get("dst_ip", "Unknown")
            dst_port = alert.get("dst_port", "")
            conf = float(alert.get("confidence", 0.0))
            count = int(alert.get("occurrence_count", 1))
            reason = str(alert.get("reason", ""))

            text = (
                f"🚨 *NTA Intrusion Alert*\n"
                f"*Severity*: `{sev}`\n"
                f"*Verdict*: `{verdict}`\n"
                f"*Source*: `{src_ip}` -> `{dst_ip}:{dst_port}`\n"
                f"*Confidence*: `{conf:.2f}`\n"
                f"*Occurrences*: `{count}`\n"
                f"*Details*: {reason}"
            )

            url = f"https://api.telegram.org/bot{token}/sendMessage"
            payload = json.dumps({"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

            with urllib.request.urlopen(req, timeout=5.0) as resp:
                status = resp.status
                if status == 200:
                    logger.info("Dispatched Telegram alert to chat %s", self.chat_id)
                    return True
                else:
                    logger.warning("Telegram Bot API returned HTTP status %d", status)
                    return False

        except Exception as exc:
            logger.warning("TelegramNotifier failed to post message: %s", exc)
            return False
