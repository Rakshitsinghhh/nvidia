"""Tests for Google Sheets deduplication, protected records, locking, and safe SMTP outreach."""

from __future__ import annotations

import os
import smtplib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.outreach.sender import resolve_smtp_settings, run_outreach
from src.research.schema import JobRecord, SHEET_COLUMNS
from src.storage.sheets import SheetsRepository


class InMemorySheetsTransport:
    """Deterministic in-memory SheetsTransport for testing persistence, dedupe, and locks."""

    def __init__(self) -> None:
        self.sheets: dict[str, dict[str, list[list[str]]]] = {}

    def get_sheet_titles(self, spreadsheet_id: str) -> list[str]:
        return list(self.sheets.get(spreadsheet_id, {}).keys())

    def create_sheet(self, spreadsheet_id: str, title: str) -> None:
        self.sheets.setdefault(spreadsheet_id, {}).setdefault(title, [])

    def read_rows(self, spreadsheet_id: str, worksheet: str) -> list[list[str]]:
        return [list(r) for r in self.sheets.get(spreadsheet_id, {}).get(worksheet, [])]

    def append_rows(
        self, spreadsheet_id: str, worksheet: str, rows: list[list[str]]
    ) -> None:
        ws = self.sheets.setdefault(spreadsheet_id, {}).setdefault(worksheet, [])
        ws.extend([list(r) for r in rows])

    def update_row(
        self, spreadsheet_id: str, worksheet: str, row_number: int, values: list[str]
    ) -> None:
        ws = self.sheets[spreadsheet_id][worksheet]
        ws[row_number - 1] = list(values)


class _FakeSMTPClient:
    def __init__(self, outcomes: list[Exception | None] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.sent: list[tuple[str, str, str, str]] = []

    def send_email(self, sender: str, recipient: str, subject: str, body: str) -> None:
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if outcome is not None:
                raise outcome
        self.sent.append((sender, recipient, subject, body))


def _make_record(
    company: str = "NVIDIA",
    job_id: str = "JR-1",
    url: str = "https://boards.greenhouse.io/nvidia/jobs/1",
    email: str = "hiring@nvidia.com",
    status: str = "qualified",
    approved: str = "TRUE",
    eligibility: str = "eligible",
    app_method: str = "email",
    sent_at: str = "",
) -> JobRecord:
    return JobRecord(
        company=company,
        website="https://nvidia.com",
        role="AI Intern",
        email=email,
        source="greenhouse",
        careers_url="https://nvidia.com/careers",
        discovered="2026-12-05T00:00:00Z",
        approved=approved,
        status=status,
        sent_at=sent_at,
        job_id=job_id,
        match_score=85,
        match_reasons="Python, PyTorch",
        evidence_url=url,
        verified_at="2026-12-05T00:00:00Z",
        provider="nvidia",
        model="nvidia/nemotron-3-ultra-550b-a55b",
        run_id="run-1",
        eligibility=eligibility,
        application_method=app_method,
    )


class SheetsAndOutreachTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transport = InMemorySheetsTransport()
        self.config = {
            "storage": {
                "research_worksheet": "NVIDIA_Research",
                "companies_worksheet": "Companies",
                "lock_worksheet": "Sender_Locks",
                "allow_merge_to_companies": False,
            },
            "outreach": {
                "enabled": False,
                "api_terms_confirmed": False,
                "rollout_approved": False,
                "daily_send_cap": 3,
                "per_run_send_cap": 3,
                "lock_ttl_seconds": 300,
                "sender_id": "nvidia-test",
                "subject_template": "Application inquiry: {role} at {company}",
            },
            "candidate_profile": {"redacted_skills": ["C++", "Python", "PyTorch"]},
        }
        self.repo = SheetsRepository(
            self.config, transport=self.transport, spreadsheet_id="sheet-123"
        )

    def test_dedupe_and_never_reset_protected_records(self) -> None:
        protected = _make_record(status="sent", sent_at="2026-12-04T10:00:00Z")
        opted_out = _make_record(
            company="OptOutCo",
            job_id="OP-1",
            url="https://jobs.lever.co/optout/1",
            email="jobs@optout.com",
            status="opted_out",
        )
        self.repo.persist_research_records([protected, opted_out])

        # Re-attempt with same normalized company+job_id and same canonical URL with trailing slash
        dup_id = _make_record(
            company="nvidia inc" if False else "NVIDIA ",
            job_id="jr-1",
            url="https://boards.greenhouse.io/nvidia/jobs/999",
            status="qualified",
        )
        dup_url = _make_record(
            company="OptOutCo",
            job_id="DIFFERENT-ID",
            url="https://jobs.lever.co/optout/1/?utm_source=test",
            status="qualified",
        )
        fresh = _make_record(
            company="FreshCo",
            job_id="FR-2",
            url="https://jobs.ashbyhq.com/fresh/2",
            status="qualified",
        )
        res = self.repo.persist_research_records([dup_id, dup_url, fresh])
        self.assertEqual(res.rows_written, 1)
        self.assertEqual(res.duplicates_skipped, 2)
        self.assertEqual(res.protected_preserved, 2)

        rows = self.repo.load_records("NVIDIA_Research")
        self.assertEqual(rows[0][1].status, "sent")
        self.assertEqual(rows[1][1].status, "opted_out")
        self.assertEqual(self.transport.read_rows("sheet-123", "NVIDIA_Research")[0], list(SHEET_COLUMNS))

    def test_merge_blocked_until_rollout_approval(self) -> None:
        self.repo.persist_research_records([_make_record()])
        with self.assertRaises(PermissionError):
            self.repo.merge_verified_to_companies()

    def test_policy_gate_blocks_live_outreach_when_unapproved(self) -> None:
        self.repo.persist_research_records([_make_record()], worksheet="Companies")
        smtp = _FakeSMTPClient()
        res = run_outreach(
            self.config,
            mode="dry-run",
            sheets_repo=self.repo,
            smtp_client=smtp,
            sender_address="me@example.com",
        )
        self.assertFalse(res.executed_live)
        self.assertEqual(res.dry_run_candidates, 1)
        self.assertEqual(len(smtp.sent), 0)

        res_live_blocked = run_outreach(
            self.config,
            mode="live",
            sheets_repo=self.repo,
            smtp_client=smtp,
            sender_address="me@example.com",
        )
        self.assertFalse(res_live_blocked.executed_live)
        self.assertEqual(len(smtp.sent), 0)

    def test_transactional_claim_ambiguous_send_and_daily_cap(self) -> None:
        self.config["outreach"].update(
            {
                "enabled": True,
                "api_terms_confirmed": True,
                "rollout_approved": True,
                "daily_send_cap": 2,
                "per_run_send_cap": 3,
            }
        )
        r1 = _make_record(company="Alpha", job_id="A1", url="https://a.com/1", email="hr@a.com")
        r2 = _make_record(company="Beta", job_id="B1", url="https://b.com/1", email="hr@b.com")
        r3 = _make_record(company="Gamma", job_id="G1", url="https://g.com/1", email="hr@g.com")
        # Portal-only record must never be claimed for email outreach
        r_portal = _make_record(
            company="PortalCo",
            job_id="P1",
            url="https://p.com/1",
            email="",
            app_method="portal",
        )
        self.repo.persist_research_records([r1, r2, r3, r_portal], worksheet="Companies")

        # First send succeeds, second hits ambiguous SMTPServerDisconnected -> review
        smtp = _FakeSMTPClient([None, smtplib.SMTPServerDisconnected("connection dropped")])
        res = run_outreach(
            self.config,
            mode="live",
            sheets_repo=self.repo,
            smtp_client=smtp,
            sender_address="me@example.com",
        )
        self.assertTrue(res.executed_live)
        self.assertEqual(res.claimed_count, 2)  # capped by daily_send_cap=2
        self.assertEqual(res.accepted_sent, 1)
        self.assertEqual(res.uncertain_review, 1)
        self.assertEqual(len(smtp.sent), 1)

        rows = dict((rec.company, rec) for _, rec in self.repo.load_records("Companies"))
        self.assertEqual(rows["Alpha"].status, "sent")
        self.assertNotEqual(rows["Alpha"].sent_at, "")
        self.assertEqual(rows["Beta"].status, "review")
        self.assertIn("Ambiguous SMTP", rows["Beta"].error)
        self.assertEqual(rows["Gamma"].status, "qualified")
        self.assertEqual(rows["PortalCo"].status, "qualified")

    def test_shared_sender_lock_blocks_concurrent_pipeline(self) -> None:
        self.assertTrue(self.repo.acquire_sender_lock("chatgpt-pipeline", ttl_seconds=300))
        self.assertFalse(self.repo.acquire_sender_lock("nvidia-pipeline", ttl_seconds=300))
        self.repo.release_sender_lock("chatgpt-pipeline")
        self.assertTrue(self.repo.acquire_sender_lock("nvidia-pipeline", ttl_seconds=300))

    def test_local_csv_fallback_persists_and_deduplicates_without_google_sheets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "storage": {
                    "local_csv_dir": tmp,
                    "research_worksheet": "NVIDIA_Research",
                    "companies_worksheet": "Companies",
                    "lock_worksheet": "Sender_Locks",
                    "allow_merge_to_companies": False,
                }
            }
            with patch.dict(os.environ, {"GOOGLE_SHEETS_ID": ""}, clear=False):
                repo1 = SheetsRepository(cfg)
                self.assertTrue(repo1.using_local_csv)
                res1 = repo1.persist_research_records([_make_record()])
                self.assertEqual(res1.rows_written, 1)
                self.assertTrue((Path(tmp) / "NVIDIA_Research.csv").exists())

                repo2 = SheetsRepository(cfg)
                res2 = repo2.persist_research_records([_make_record()])
                self.assertEqual(res2.rows_written, 0)
                self.assertEqual(res2.duplicates_skipped, 1)

    def test_resolve_smtp_settings_uses_gmail_fallback(self) -> None:
        env = {
            "GMAIL_USER": "me@gmail.com",
            "GMAIL_APP_PASSWORD": "app-password-secret",
            "SMTP_HOST": "",
            "SMTP_USER": "",
            "SMTP_PASSWORD": "",
            "SMTP_FROM": "",
        }
        with patch.dict(os.environ, env, clear=False):
            settings = resolve_smtp_settings()
        self.assertEqual(settings.host, "smtp.gmail.com")
        self.assertEqual(settings.port, 587)
        self.assertEqual(settings.username, "me@gmail.com")
        self.assertEqual(settings.password, "app-password-secret")
        self.assertEqual(settings.sender, "me@gmail.com")


if __name__ == "__main__":
    unittest.main()
