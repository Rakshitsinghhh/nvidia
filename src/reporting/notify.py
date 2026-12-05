"""Email and Telegram summary reporting (runs even on failure, reports partial failures explicitly)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from src.config import sanitize_text
from src.outreach.sender import (
    SMTPClientProtocol,
    StandardSMTPClient,
    resolve_smtp_settings,
)
from src.research.fetch import compute_backoff_delay, parse_retry_after
from src.research.schema import RunMetrics


@dataclass
class NotifyResult:
    """Outcome of attempting both email and Telegram run summaries."""

    email_sent: bool = False
    telegram_sent: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def partial_failure(self) -> bool:
        return bool(self.errors) and (self.email_sent or self.telegram_sent)


def format_run_summary(metrics: RunMetrics) -> str:
    """Render a concise, secret-safe summary covering all required evaluation metrics."""
    status_label = metrics.status
    if metrics.status == "completed_zero_results":
        status_label = "completed_zero_results (0 verified jobs; research succeeded)"
    elif metrics.status == "partial_failure":
        status_label = "partial_failure (completed with errors)"

    lines = [
        f"NVIDIA Job Research Summary [{metrics.mode}]",
        f"Status: {status_label}",
        f"Run ID: {metrics.run_id}",
        f"Run URL: {metrics.run_url or 'N/A'}",
        f"Duration: {metrics.duration_seconds:.1f}s",
        f"Queries: {metrics.queries_executed}",
        f"Fetched Pages: {metrics.fetched_pages}",
        f"Verified Jobs: {metrics.verified_jobs}",
        f"Qualified Matches: {metrics.matches}",
        f"Review Leads: {metrics.review_leads}",
        f"Rejected Jobs: {metrics.rejected_jobs}",
        f"Duplicates Skipped: {metrics.duplicates}",
        f"Rows Written: {metrics.rows_written}",
        f"Actual Accepted Emails: {metrics.actual_accepted_emails}",
        f"Dry-Run Candidates (not sent): {metrics.dry_run_candidates}",
        f"Portal-Only Leads: {metrics.portal_only_leads}",
        f"Remaining Backlog: {metrics.remaining_backlog}",
    ]

    if metrics.model_usage:
        lines.append("Model Usage:")
        for model_name, stats in sorted(metrics.model_usage.items()):
            lines.append(
                f"  - {model_name}: calls={stats.get('calls', 0)}, "
                f"retries={stats.get('retries', 0)}, "
                f"malformed_retries={stats.get('malformed_retries', 0)}, "
                f"errors={stats.get('errors', 0)}, "
                f"tokens={stats.get('prompt_tokens', 0)}+{stats.get('completion_tokens', 0)}"
            )
    else:
        lines.append("Model Usage: none")

    if metrics.errors:
        lines.append(f"Errors ({len(metrics.errors)}):")
        for err in metrics.errors[:10]:
            lines.append(f"  - {sanitize_text(err)}")
    else:
        lines.append("Errors: none")

    return sanitize_text("\n".join(lines))


def send_telegram_summary(
    text: str,
    bot_token: str | None = None,
    chat_id: str | None = None,
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
    session: requests.Session | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Send summary message via Telegram Bot API with timeout and bounded Retry-After backoff."""
    token = (bot_token if bot_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not cid:
        raise RuntimeError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set")

    http = session or requests.Session()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": sanitize_text(text, extra_secrets=[token])[:4000],
        "disable_web_page_preview": True,
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = http.post(url, json=payload, timeout=timeout_seconds)
            if resp.status_code in (429, 503) and attempt < max_retries:
                retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                sleep_fn(compute_backoff_delay(attempt, retry_after=retry_after))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    sanitize_text(
                        f"Telegram API HTTP {resp.status_code}: {resp.text[:200]}",
                        extra_secrets=[token],
                    )
                )
            return
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_fn(compute_backoff_delay(attempt))

    raise RuntimeError(
        sanitize_text(f"Telegram notification failed: {last_exc}", extra_secrets=[token])
    ) from last_exc


def send_email_summary(
    subject: str,
    body: str,
    smtp_client: SMTPClientProtocol | None = None,
    timeout_seconds: float = 15.0,
) -> None:
    """Send summary email using SMTP_* or GMAIL_USER / GMAIL_APP_PASSWORD credentials."""
    if smtp_client is None:
        settings = resolve_smtp_settings()
        sender = settings.sender
        recipient = os.environ.get("REPORT_EMAIL_TO", sender).strip() or sender
        smtp_client = StandardSMTPClient(
            host=settings.host,
            port=settings.port,
            username=settings.username,
            password=settings.password,
            timeout_seconds=timeout_seconds,
            use_ssl=settings.use_ssl,
        )
    else:
        sender = (
            os.environ.get("SMTP_FROM", "").strip()
            or os.environ.get("SMTP_USER", "").strip()
            or os.environ.get("GMAIL_USER", "").strip()
        )
        recipient = os.environ.get("REPORT_EMAIL_TO", sender).strip()
        if not sender or not recipient:
            raise RuntimeError(
                "SMTP_FROM/SMTP_USER/GMAIL_USER and REPORT_EMAIL_TO must be set"
            )

    smtp_client.send_email(sender, recipient, subject, sanitize_text(body))


def notify_run_summary(
    metrics: RunMetrics,
    config: dict[str, Any],
    smtp_client: SMTPClientProtocol | None = None,
    session: requests.Session | None = None,
) -> NotifyResult:
    """Always attempt both email and Telegram summaries, capturing partial failures."""
    reporting_cfg = config.get("reporting", {})
    timeout = float(reporting_cfg.get("request_timeout_seconds", 15))
    summary_text = format_run_summary(metrics)
    subject = f"[NVIDIA Job Research] {metrics.mode} - {metrics.status} ({metrics.run_id})"
    result = NotifyResult()

    if bool(reporting_cfg.get("email_enabled", True)):
        try:
            send_email_summary(
                subject=subject,
                body=summary_text,
                smtp_client=smtp_client,
                timeout_seconds=timeout,
            )
            result.email_sent = True
        except Exception as exc:
            result.errors.append(f"email: {sanitize_text(str(exc))}")

    if bool(reporting_cfg.get("telegram_enabled", True)):
        try:
            send_telegram_summary(
                text=summary_text,
                timeout_seconds=timeout,
                session=session,
            )
            result.telegram_sent = True
        except Exception as exc:
            result.errors.append(f"telegram: {sanitize_text(str(exc))}")

    return result
