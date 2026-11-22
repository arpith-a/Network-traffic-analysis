"""
src/nta/storage/__init__.py
---------------------------
Persistent SQLite telemetry storage and deduplicating alert management.
"""

from nta.storage.alert_manager import AlertManager
from nta.storage.database import TelemetryDatabase
from nta.storage.notifiers import (
    BaseNotifier,
    ConsoleNotifier,
    EmailNotifier,
    TelegramNotifier,
)

__all__ = [
    "TelemetryDatabase",
    "AlertManager",
    "BaseNotifier",
    "ConsoleNotifier",
    "EmailNotifier",
    "TelegramNotifier",
]
