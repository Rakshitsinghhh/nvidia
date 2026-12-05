"""Transactional email outreach stage with strict policy gating and ambiguity safety."""

from __future__ import annotations

import os
import smtplib
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Any, Protocol

from src.config import sanitize_text
from src.research.schema import utc_now_iso
from src.storage.sheets import ClaimedRow, SheetsRepository


class SMTPClientProtocol(Protocol):
    """Minimal SMTP client interface for live sending and unit-test injection."""

    def send_email(
        self, sender: str, recipient: str, subject: str, body: str
    ) -> None: ...


class StandardSMTPClient:
    """TLS-authenticated SMTP sender using explicit request timeouts."""

    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        password: str,
        timeout_seconds: float = 20.0,
        use_ssl: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.timeout_seconds = timeout_seconds
        self.use_ssl = use_ssl

    def send_email(
        self, sender: str, recipient: str, subject: str, body: str
    ) -> None:
        msg = EmailMessage()
        msg["From"] = sender
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.set_content(body)

        if self.use_ssl:
            with smtplib.SMTP_SSL(
                self.host, self.port, timeout=self.timeout_seconds
            ) as smtp:
                if self.username:
                    smtp.login(self.username, self.password)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(
                self.host, self.port, timeout=self.timeout_seconds
            ) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                if self.username:
                    smtp.login(self.username, self.password)
                smtp.send_message(msg)


@dataclass
class PolicyDecision:
    """Result of checking whether live outreach is permitted."""

    allowed: bool
    reason: str


@dataclass
class OutreachResult:
    """Summary of outreach execution (live or dry-run/blocked)."""

    executed_live: bool
    policy_reason: str
    claimed_count: int = 0
    accepted_sent: int = 0
    uncertain_review: int = 0
    dry_run_candidates: int = 0
    errors: list[str] = field(default_factory=list)


def evaluate_outreach_policy(config: dict[str, Any], mode: str) -> PolicyDecision:
    """Verify all mandatory safety and approval gates before allowing live SMTP sends."""
    if mode != "live":
        return PolicyDecision(
            allowed=False, reason=f"Mode is {mode!r}; real outreach requires 'live'"
        )
    outreach_cfg = config.get("outreach", {})
    if not bool(outreach_cfg.get("enabled", False)):
        return PolicyDecision(allowed=False, reason="outreach.enabled is false in config")
    if not bool(outreach_cfg.get("api_terms_confirmed", False)):
        return PolicyDecision(
            allowed=False, reason="outreach.api_terms_confirmed is false"
        )
    if not bool(outreach_cfg.get("rollout_approved", False)):
        return PolicyDecision(
            allowed=False, reason="outreach.rollout_approved is false"
        )
    return PolicyDecision(allowed=True, reason="Live mode and policy checks passed")


@dataclass
class SMTPSettings:
    """Resolved SMTP connection settings supporting both generic SMTP_* and GMAIL_* env vars."""

    host: str
    port: int
    username: str
    password: str
    sender: str
    use_ssl: bool = False


def resolve_smtp_settings() -> SMTPSettings:
    """Resolve SMTP settings from SMTP_* env vars or GMAIL_USER / GMAIL_APP_PASSWORD."""
    gmail_user = os.environ.get("GMAIL_USER", "").strip()
    gmail_app_password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()

    host = os.environ.get("SMTP_HOST", "").strip() or (
        "smtp.gmail.com" if gmail_user else ""
    )
    port_raw = os.environ.get("SMTP_PORT", "587").strip() or "587"
    user = os.environ.get("SMTP_USER", "").strip() or gmail_user
    password = os.environ.get("SMTP_PASSWORD", "").strip() or gmail_app_password
    sender = os.environ.get("SMTP_FROM", "").strip() or user
    use_ssl = os.environ.get("SMTP_USE_SSL", "false").strip().lower() == "true"

    if not host or not sender:
        raise RuntimeError(
            "SMTP credentials missing: set GMAIL_USER/GMAIL_APP_PASSWORD or SMTP_HOST/SMTP_FROM"
        )

    return SMTPSettings(
        host=host,
        port=int(port_raw),
        username=user,
        password=password,
        sender=sender,
        use_ssl=use_ssl,
    )


def _build_smtp_client_from_env(config: dict[str, Any]) -> tuple[SMTPClientProtocol, str]:
    settings = resolve_smtp_settings()
    timeout = float(config.get("outreach", {}).get("smtp_timeout_seconds", 20))
    return (
        StandardSMTPClient(
            host=settings.host,
            port=settings.port,
            username=settings.username,
            password=settings.password,
            timeout_seconds=timeout,
            use_ssl=settings.use_ssl,
        ),
        settings.sender,
    )


def _compose_outreach_body(claimed: ClaimedRow, config: dict[str, Any]) -> tuple[str, str]:
    rec = claimed.record
    template = str(
        config.get("outreach", {}).get(
            "subject_template", "Application inquiry: {role} at {company}"
        )
    )
    subject = template.format(role=rec.role, company=rec.company)
    skills = ", ".join(config.get("candidate_profile", {}).get("redacted_skills", []))
    applicant_name = os.environ.get("APPLICANT_NAME", "").strip()
    profile_url = os.environ.get("PROFILE_URL", "").strip()
    sign_off = applicant_name or "Candidate"
    profile_line = f"Profile: {profile_url}\n" if profile_url else ""
    body = (
        f"Hello {rec.company} Hiring Team,\n\n"
        f"I am reaching out regarding the {rec.role} opening ({rec.evidence_url}).\n"
        f"My background includes {skills}.\n"
        f"{profile_line}\n"
        f"Thank you for your time and consideration.\n{sign_off}\n"
    )
    return subject, body


def _is_ambiguous_smtp_error(exc: Exception) -> bool:
    """Distinguish uncertain post-DATA delivery states from definite pre-send failures."""
    if isinstance(
        exc,
        (
            smtplib.SMTPServerDisconnected,
            smtplib.SMTPDataError,
            TimeoutError,
            OSError,
        ),
    ):
        return True
    return isinstance(exc, smtplib.SMTPException) and not isinstance(
        exc, (smtplib.SMTPAuthenticationError, smtplib.SMTPRecipientsRefused)
    )


def run_outreach(
    config: dict[str, Any],
    mode: str,
    sheets_repo: SheetsRepository,
    smtp_client: SMTPClientProtocol | None = None,
    sender_address: str | None = None,
) -> OutreachResult:
    """Execute transactional outreach if policy checks pass, else produce a safe dry-run count."""
    policy = evaluate_outreach_policy(config, mode)
    outreach_cfg = config.get("outreach", {})
    target_ws = str(
        config.get("storage", {}).get("companies_worksheet", "Companies")
    )

    if not policy.allowed:
        dry_count = 0
        if mode == "dry-run" and sheets_repo.spreadsheet_id:
            try:
                rows = sheets_repo.load_records(target_ws)
                dry_count = sum(
                    1
                    for _, rec in rows
                    if rec.status.strip().lower() in ("qualified", "pending")
                    and rec.approved.strip().upper() in ("TRUE", "YES", "1")
                    and rec.application_method.strip().lower() == "email"
                    and rec.email.strip()
                )
            except Exception:
                dry_count = 0
        return OutreachResult(
            executed_live=False,
            policy_reason=policy.reason,
            dry_run_candidates=dry_count,
        )

    owner_id = str(outreach_cfg.get("sender_id", "nvidia-research-pipeline"))
    ttl = int(outreach_cfg.get("lock_ttl_seconds", 300))
    if not sheets_repo.acquire_sender_lock(owner_id, ttl_seconds=ttl):
        return OutreachResult(
            executed_live=False,
            policy_reason="Could not acquire shared sender lock (another sender is active)",
        )

    accepted = 0
    uncertain = 0
    claimed: list[ClaimedRow] = []
    errors: list[str] = []

    try:
        if smtp_client is None:
            client, from_addr = _build_smtp_client_from_env(config)
        else:
            client = smtp_client
            from_addr = sender_address or os.environ.get("SMTP_FROM", "").strip()
            if not from_addr:
                raise RuntimeError("sender_address or SMTP_FROM is required")

        per_run_cap = int(outreach_cfg.get("per_run_send_cap", 3))
        daily_cap = int(outreach_cfg.get("daily_send_cap", 3))
        claimed = sheets_repo.claim_pending_rows(
            worksheet=target_ws, per_run_cap=per_run_cap, daily_cap=daily_cap
        )

        for row in claimed:
            subject, body = _compose_outreach_body(row, config)
            try:
                client.send_email(from_addr, row.record.email.strip(), subject, body)
                sheets_repo.finalize_claimed_row(
                    row, status="sent", sent_at=utc_now_iso()
                )
                accepted += 1
            except Exception as exc:
                safe_err = sanitize_text(str(exc))
                if _is_ambiguous_smtp_error(exc):
                    # Uncertain delivery goes to 'review' and is NEVER automatically retried.
                    sheets_repo.finalize_claimed_row(
                        row, status="review", error=f"Ambiguous SMTP delivery: {safe_err}"
                    )
                    uncertain += 1
                else:
                    sheets_repo.finalize_claimed_row(
                        row, status="error", error=safe_err
                    )
                errors.append(f"Row {row.row_number}: {safe_err}")
    except Exception as exc:
        errors.append(sanitize_text(str(exc)))
    finally:
        try:
            sheets_repo.release_sender_lock(owner_id)
        except Exception as exc:
            errors.append(f"Lock release warning: {sanitize_text(str(exc))}")

    return OutreachResult(
        executed_live=True,
        policy_reason=policy.reason,
        claimed_count=len(claimed),
        accepted_sent=accepted,
        uncertain_review=uncertain,
        errors=errors,
    )
