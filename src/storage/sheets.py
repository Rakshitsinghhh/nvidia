"""Google Sheets persistence via WIF/Service Account with deduplication and transactional locks."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import requests

from src.research.fetch import canonicalize_url
from src.research.schema import (
    PROTECTED_STATUSES,
    SHEET_COLUMNS,
    JobRecord,
    utc_now_iso,
)

try:
    import google.auth
    from google.auth.transport.requests import Request as GoogleAuthRequest

    HAS_GOOGLE_AUTH = True
except ImportError:  # pragma: no cover - fallback when google-auth is absent
    google = None  # type: ignore[assignment]
    GoogleAuthRequest = None  # type: ignore[assignment]
    HAS_GOOGLE_AUTH = False

SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
_SHEETS_API_BASE = "https://sheets.googleapis.com/v4/spreadsheets"


class SheetsTransport(Protocol):
    """Abstract worksheet transport for Google Sheets API or deterministic test doubles."""

    def get_sheet_titles(self, spreadsheet_id: str) -> list[str]: ...
    def create_sheet(self, spreadsheet_id: str, title: str) -> None: ...
    def read_rows(self, spreadsheet_id: str, worksheet: str) -> list[list[str]]: ...
    def append_rows(
        self, spreadsheet_id: str, worksheet: str, rows: list[list[str]]
    ) -> None: ...
    def update_row(
        self, spreadsheet_id: str, worksheet: str, row_number: int, values: list[str]
    ) -> None: ...


class GoogleSheetsTransport:
    """Google Sheets REST v4 client authenticated via ADC / Workload Identity Federation."""

    def __init__(
        self,
        access_token: str | None = None,
        timeout_seconds: float = 20.0,
        session: requests.Session | None = None,
    ) -> None:
        self._static_token = access_token
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()
        self._credentials: Any = None

    def _get_token(self) -> str:
        if self._static_token:
            return self._static_token
        if not HAS_GOOGLE_AUTH or google is None or GoogleAuthRequest is None:
            raise RuntimeError(
                "google-auth is required for Workload Identity Federation / ADC access"
            )
        if self._credentials is None:
            creds, _ = google.auth.default(scopes=[SHEETS_SCOPE])
            self._credentials = creds
        if not self._credentials.valid:
            self._credentials.refresh(GoogleAuthRequest())
        return str(self._credentials.token)

    def _request(
        self, method: str, path: str, json_body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        token = self._get_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        resp = self.session.request(
            method,
            f"{_SHEETS_API_BASE}{path}",
            headers=headers,
            json=json_body,
            timeout=self.timeout_seconds,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Google Sheets API error {resp.status_code}: {resp.text[:300]}"
            )
        return resp.json() if resp.text else {}

    def get_sheet_titles(self, spreadsheet_id: str) -> list[str]:
        data = self._request("GET", f"/{spreadsheet_id}?fields=sheets.properties.title")
        return [
            str(sheet.get("properties", {}).get("title", ""))
            for sheet in data.get("sheets", [])
        ]

    def create_sheet(self, spreadsheet_id: str, title: str) -> None:
        self._request(
            "POST",
            f"/{spreadsheet_id}:batchUpdate",
            json_body={"requests": [{"addSheet": {"properties": {"title": title}}}]},
        )

    def read_rows(self, spreadsheet_id: str, worksheet: str) -> list[list[str]]:
        range_ref = quote(f"{worksheet}!A1:U", safe="!:")
        data = self._request("GET", f"/{spreadsheet_id}/values/{range_ref}")
        raw_values = data.get("values", [])
        return [[str(cell) for cell in row] for row in raw_values]

    def append_rows(
        self, spreadsheet_id: str, worksheet: str, rows: list[list[str]]
    ) -> None:
        if not rows:
            return
        range_ref = quote(f"{worksheet}!A1", safe="!:")
        self._request(
            "POST",
            f"/{spreadsheet_id}/values/{range_ref}:append?valueInputOption=RAW&insertDataOption=INSERT_ROWS",
            json_body={"values": rows},
        )

    def update_row(
        self, spreadsheet_id: str, worksheet: str, row_number: int, values: list[str]
    ) -> None:
        range_ref = quote(f"{worksheet}!A{row_number}:U{row_number}", safe="!:")
        self._request(
            "PUT",
            f"/{spreadsheet_id}/values/{range_ref}?valueInputOption=RAW",
            json_body={"values": [values]},
        )


class LocalCsvSheetsTransport:
    """CSV-backed SheetsTransport fallback when Google Sheets/WIF is not configured."""

    def __init__(self, base_dir: str | Path = "state/sheets") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _csv_path(self, worksheet: str) -> Path:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", worksheet).strip("_") or "sheet"
        return self.base_dir / f"{safe_name}.csv"

    def get_sheet_titles(self, spreadsheet_id: str) -> list[str]:
        return sorted(p.stem for p in self.base_dir.glob("*.csv"))

    def create_sheet(self, spreadsheet_id: str, title: str) -> None:
        path = self._csv_path(title)
        if not path.exists():
            path.write_text("", encoding="utf-8")

    def read_rows(self, spreadsheet_id: str, worksheet: str) -> list[list[str]]:
        path = self._csv_path(worksheet)
        if not path.exists() or path.stat().st_size == 0:
            return []
        with path.open("r", encoding="utf-8", newline="") as fh:
            return [list(row) for row in csv.reader(fh)]

    def append_rows(
        self, spreadsheet_id: str, worksheet: str, rows: list[list[str]]
    ) -> None:
        if not rows:
            return
        path = self._csv_path(worksheet)
        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerows(rows)

    def update_row(
        self, spreadsheet_id: str, worksheet: str, row_number: int, values: list[str]
    ) -> None:
        rows = self.read_rows(spreadsheet_id, worksheet)
        while len(rows) < row_number:
            rows.append([])
        rows[row_number - 1] = list(values)
        path = self._csv_path(worksheet)
        tmp_path = path.with_suffix(".csv.tmp")
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerows(rows)
        tmp_path.replace(path)


def normalize_company_name(company: str) -> str:
    """Normalize company names for consistent deduplication keys."""
    return re.sub(r"[^a-z0-9]+", "", company.lower().strip())


def record_dedupe_keys(record: JobRecord) -> list[str]:
    """Generate canonical deduplication keys: company+job_id and canonical job URL."""
    keys: list[str] = []
    comp = normalize_company_name(record.company)
    if comp and record.job_id.strip():
        keys.append(f"id::{comp}::{record.job_id.strip().lower()}")
    if record.evidence_url.strip():
        keys.append(f"url::{canonicalize_url(record.evidence_url)}")
    return keys


@dataclass
class PersistResult:
    """Summary of persisting research records to Google Sheets."""

    worksheet: str
    rows_written: int
    duplicates_skipped: int
    protected_preserved: int


@dataclass
class ClaimedRow:
    """A pending email outreach row claimed transactionally as 'sending'."""

    worksheet: str
    row_number: int
    record: JobRecord


class SheetsRepository:
    """High-level persistence, dedupe, protected-status preservation, and sender locking."""

    def __init__(
        self,
        config: dict[str, Any],
        transport: SheetsTransport | None = None,
        spreadsheet_id: str | None = None,
    ) -> None:
        self.config = config
        storage_cfg = config.get("storage", {})
        id_env = str(storage_cfg.get("spreadsheet_id_env", "GOOGLE_SHEETS_ID"))
        raw_sid = (
            spreadsheet_id
            if spreadsheet_id is not None
            else os.environ.get(id_env, "").strip()
        )
        self.research_worksheet = str(
            storage_cfg.get("research_worksheet", "NVIDIA_Research")
        )
        self.companies_worksheet = str(
            storage_cfg.get("companies_worksheet", "Companies")
        )
        self.lock_worksheet = str(storage_cfg.get("lock_worksheet", "Sender_Locks"))
        self.allow_merge_to_companies = bool(
            storage_cfg.get("allow_merge_to_companies", False)
        )
        if transport is not None:
            self.transport = transport
            self.spreadsheet_id = raw_sid or "local-csv"
            self.using_local_csv = False
        elif raw_sid:
            self.transport = GoogleSheetsTransport()
            self.spreadsheet_id = raw_sid
            self.using_local_csv = False
        else:
            local_dir = str(storage_cfg.get("local_csv_dir", "state/sheets"))
            self.transport = LocalCsvSheetsTransport(base_dir=local_dir)
            self.spreadsheet_id = "local-csv"
            self.using_local_csv = True

    def _require_spreadsheet_id(self) -> str:
        if not self.spreadsheet_id:
            raise RuntimeError("Spreadsheet ID is not configured")
        return self.spreadsheet_id

    def ensure_worksheet_header(self, worksheet: str, header: tuple[str, ...] = SHEET_COLUMNS) -> None:
        """Create worksheet if missing and ensure expected header columns are present."""
        sid = self._require_spreadsheet_id()
        titles = self.transport.get_sheet_titles(sid)
        if worksheet not in titles:
            self.transport.create_sheet(sid, worksheet)
            self.transport.append_rows(sid, worksheet, [list(header)])
            return
        rows = self.transport.read_rows(sid, worksheet)
        if not rows:
            self.transport.append_rows(sid, worksheet, [list(header)])
            return
        existing_header = rows[0]
        if len(existing_header) < len(header):
            merged_header = list(existing_header) + [
                col for col in header if col not in existing_header
            ]
            self.transport.update_row(sid, worksheet, 1, merged_header)

    def load_records(self, worksheet: str) -> list[tuple[int, JobRecord]]:
        """Read all data rows from a worksheet with 1-based sheet row numbers."""
        sid = self._require_spreadsheet_id()
        rows = self.transport.read_rows(sid, worksheet)
        if len(rows) <= 1:
            return []
        result: list[tuple[int, JobRecord]] = []
        for idx, raw_row in enumerate(rows[1:], start=2):
            if not any(cell.strip() for cell in raw_row):
                continue
            result.append((idx, JobRecord.from_sheet_row(raw_row)))
        return result

    def persist_research_records(
        self, records: list[JobRecord], worksheet: str | None = None
    ) -> PersistResult:
        """Deduplicate and append new research records without touching protected statuses."""
        target_ws = worksheet or self.research_worksheet
        self.ensure_worksheet_header(target_ws)
        existing = self.load_records(target_ws)

        seen_keys: dict[str, str] = {}
        for _, rec in existing:
            for key in record_dedupe_keys(rec):
                seen_keys[key] = rec.status.strip().lower()

        to_append: list[list[str]] = []
        duplicates_skipped = 0
        protected_preserved = 0

        for rec in records:
            keys = record_dedupe_keys(rec)
            matched_statuses = [seen_keys[k] for k in keys if k in seen_keys]
            if matched_statuses:
                duplicates_skipped += 1
                if any(st in PROTECTED_STATUSES for st in matched_statuses):
                    protected_preserved += 1
                continue
            to_append.append(rec.to_sheet_row())
            for k in keys:
                seen_keys[k] = rec.status.strip().lower()

        if to_append:
            self.transport.append_rows(self._require_spreadsheet_id(), target_ws, to_append)

        return PersistResult(
            worksheet=target_ws,
            rows_written=len(to_append),
            duplicates_skipped=duplicates_skipped,
            protected_preserved=protected_preserved,
        )

    def merge_verified_to_companies(self) -> PersistResult:
        """Merge approved/qualified leads into Companies ONLY when allow_merge_to_companies=true."""
        if not self.allow_merge_to_companies:
            raise PermissionError(
                "Merging to Companies is disabled until rollout approval (allow_merge_to_companies=false)"
            )
        self.ensure_worksheet_header(self.companies_worksheet)
        research_rows = self.load_records(self.research_worksheet)
        verified = [
            rec
            for _, rec in research_rows
            if rec.status.strip().lower() in ("qualified", "pending")
            and rec.eligibility == "eligible"
        ]
        return self.persist_research_records(verified, worksheet=self.companies_worksheet)

    def acquire_sender_lock(self, owner_id: str, ttl_seconds: int = 300) -> bool:
        """Acquire a shared transactional sender lock row to prevent dual-pipeline sending."""
        sid = self._require_spreadsheet_id()
        header = ("LockName", "OwnerID", "AcquiredAt", "ExpiresAt")
        self.ensure_worksheet_header(self.lock_worksheet, header=header)
        rows = self.transport.read_rows(sid, self.lock_worksheet)
        now_ts = datetime.now(timezone.utc).timestamp()

        lock_row_idx: int | None = None
        for idx, raw in enumerate(rows[1:], start=2):
            if raw and raw[0] == "outreach_sender":
                lock_row_idx = idx
                current_owner = raw[1] if len(raw) > 1 else ""
                expires_raw = raw[3] if len(raw) > 3 else ""
                try:
                    expires_ts = float(expires_raw) if expires_raw else 0.0
                except ValueError:
                    expires_ts = 0.0
                if current_owner and current_owner != owner_id and expires_ts > now_ts:
                    return False
                break

        expires_at = f"{now_ts + ttl_seconds:.3f}"
        payload = ["outreach_sender", owner_id, utc_now_iso(), expires_at]
        if lock_row_idx is None:
            self.transport.append_rows(sid, self.lock_worksheet, [payload])
        else:
            self.transport.update_row(sid, self.lock_worksheet, lock_row_idx, payload)

        # Read-after-write verification to reduce race window on Sheets API.
        verified_rows = self.transport.read_rows(sid, self.lock_worksheet)
        for raw in verified_rows[1:]:
            if raw and raw[0] == "outreach_sender":
                return len(raw) > 1 and raw[1] == owner_id
        return False

    def release_sender_lock(self, owner_id: str) -> None:
        """Release the shared transactional sender lock if held by owner_id."""
        sid = self._require_spreadsheet_id()
        rows = self.transport.read_rows(sid, self.lock_worksheet)
        for idx, raw in enumerate(rows[1:], start=2):
            if raw and raw[0] == "outreach_sender" and len(raw) > 1 and raw[1] == owner_id:
                self.transport.update_row(
                    sid, self.lock_worksheet, idx, ["outreach_sender", "", "", "0"]
                )
                return

    def _collect_blocked_contacts_and_today_sends(
        self, worksheets: list[str]
    ) -> tuple[set[str], set[str], int]:
        today_prefix = utc_now_iso()[:10]
        blocked_emails: set[str] = set()
        blocked_domains: set[str] = set()
        sent_today = 0

        sid = self._require_spreadsheet_id()
        existing_titles = set(self.transport.get_sheet_titles(sid))
        for ws in worksheets:
            if ws not in existing_titles:
                continue
            for _, rec in self.load_records(ws):
                st = rec.status.strip().lower()
                email_l = rec.email.strip().lower()
                if st in PROTECTED_STATUSES | {"sending"} and email_l:
                    blocked_emails.add(email_l)
                    if "@" in email_l:
                        blocked_domains.add(email_l.split("@", 1)[1])
                if st == "sent" and rec.sent_at.startswith(today_prefix):
                    sent_today += 1
        return blocked_emails, blocked_domains, sent_today

    def claim_pending_rows(
        self,
        worksheet: str,
        per_run_cap: int,
        daily_cap: int,
    ) -> list[ClaimedRow]:
        """Claim approved eligible email rows as 'sending' before SMTP."""
        sid = self._require_spreadsheet_id()
        blocked_emails, blocked_domains, sent_today = (
            self._collect_blocked_contacts_and_today_sends(
                [self.companies_worksheet, self.research_worksheet]
            )
        )
        remaining_daily = max(0, daily_cap - sent_today)
        limit = min(per_run_cap, remaining_daily)
        if limit <= 0:
            return []

        claimed: list[ClaimedRow] = []
        for row_num, rec in self.load_records(worksheet):
            if len(claimed) >= limit:
                break
            st = rec.status.strip().lower()
            if st in PROTECTED_STATUSES or st == "sending":
                continue
            if st not in ("qualified", "pending"):
                continue
            if rec.approved.strip().upper() not in ("TRUE", "YES", "1"):
                continue
            if rec.eligibility.strip().lower() != "eligible":
                continue
            if rec.application_method.strip().lower() != "email":
                continue
            email_l = rec.email.strip().lower()
            if not email_l or "@" not in email_l:
                continue
            domain = email_l.split("@", 1)[1]
            if email_l in blocked_emails or domain in blocked_domains:
                continue

            rec.status = "sending"
            rec.error = ""
            self.transport.update_row(sid, worksheet, row_num, rec.to_sheet_row())
            blocked_emails.add(email_l)
            blocked_domains.add(domain)
            claimed.append(ClaimedRow(worksheet=worksheet, row_number=row_num, record=rec))

        return claimed

    def finalize_claimed_row(
        self,
        claimed: ClaimedRow,
        status: str,
        error: str = "",
        sent_at: str = "",
    ) -> None:
        """Persist final send outcome ('sent', 'review', or 'error') after SMTP attempt."""
        sid = self._require_spreadsheet_id()
        claimed.record.status = status
        claimed.record.error = error
        if sent_at:
            claimed.record.sent_at = sent_at
        self.transport.update_row(
            sid, claimed.worksheet, claimed.row_number, claimed.record.to_sheet_row()
        )
