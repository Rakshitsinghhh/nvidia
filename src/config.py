"""Configuration loader and secret-safe sanitization helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")

_SECRET_ENV_KEYS = (
    "NVIDIA_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "SMTP_PASSWORD",
    "SMTP_PASS",
    "GMAIL_APP_PASSWORD",
    "GCP_WIF_PROVIDER",
    "GCP_SERVICE_ACCOUNT",
    "GOOGLE_APPLICATION_CREDENTIALS",
)

_REDACT_PATTERNS = [
    re.compile(r"(nvapi-[A-Za-z0-9_-]{8,})"),
    re.compile(r"(bot\d{6,}:[A-Za-z0-9_-]{15,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]{10,})", re.IGNORECASE),
]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML pipeline configuration from disk."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config root in {cfg_path}: expected mapping")
    return data


def sanitize_text(text: str, extra_secrets: list[str] | None = None) -> str:
    """Redact known environment secrets and token patterns before logging or reporting."""
    if not text:
        return text
    masked = text
    for env_key in _SECRET_ENV_KEYS:
        val = os.environ.get(env_key)
        if val and len(val) >= 6:
            masked = masked.replace(val, f"[REDACTED:{env_key}]")
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6:
                masked = masked.replace(secret, "[REDACTED]")
    for pattern in _REDACT_PATTERNS:
        masked = pattern.sub("[REDACTED_TOKEN]", masked)
    return masked
