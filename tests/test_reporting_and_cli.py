"""Tests for reporting, secret redaction, partial failure handling, and CLI staging/reruns."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main as cli_main
from src.config import sanitize_text
from src.reporting.notify import format_run_summary, notify_run_summary
from src.research.schema import RunMetrics


class _FakeNotifySMTP:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.messages: list[tuple[str, str, str, str]] = []

    def send_email(self, sender: str, recipient: str, subject: str, body: str) -> None:
        if self.fail:
            raise RuntimeError("SMTP unavailable")
        self.messages.append((sender, recipient, subject, body))


class _FakeTelegramSession:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code
        self.calls: list[dict[str, object]] = []

    def post(self, url: str, json: dict[str, object], timeout: float) -> object:
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        return SimpleNamespace(status_code=self.status_code, text="ok", headers={})


class ReportingAndCLITests(unittest.TestCase):
    def test_sanitize_text_redacts_secrets(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NVIDIA_API_KEY": "nvapi-secret123456",
                "TELEGRAM_BOT_TOKEN": "123456:ABCdefGHIjkl",
                "GMAIL_APP_PASSWORD": "my-gmail-app-password",
            },
        ):
            masked = sanitize_text(
                "Failure calling nvapi-secret123456 with my-gmail-app-password and bot987654:XYZ123456789012345"
            )
            self.assertNotIn("nvapi-secret123456", masked)
            self.assertNotIn("my-gmail-app-password", masked)
            self.assertNotIn("XYZ123456789012345", masked)
            self.assertIn("[REDACTED:NVIDIA_API_KEY]", masked)
            self.assertIn("[REDACTED:GMAIL_APP_PASSWORD]", masked)

    def test_summary_distinguishes_zero_results_and_handles_partial_notification_failure(
        self,
    ) -> None:
        metrics = RunMetrics(
            run_id="gh-42",
            run_url="https://github.com/user/repo/actions/runs/42",
            mode="research-only",
            status="completed_zero_results",
            queries_executed=10,
            fetched_pages=5,
            verified_jobs=0,
            dry_run_candidates=2,
            actual_accepted_emails=0,
        )
        summary = format_run_summary(metrics)
        self.assertIn("completed_zero_results (0 verified jobs; research succeeded)", summary)
        self.assertIn("Actual Accepted Emails: 0", summary)
        self.assertIn("Dry-Run Candidates (not sent): 2", summary)

        cfg = {"reporting": {"email_enabled": True, "telegram_enabled": True}}
        with patch.dict(
            os.environ,
            {
                "SMTP_FROM": "bot@example.com",
                "REPORT_EMAIL_TO": "owner@example.com",
                "TELEGRAM_BOT_TOKEN": "123456:SecretTokenValue",
                "TELEGRAM_CHAT_ID": "99999",
            },
        ):
            res = notify_run_summary(
                metrics,
                cfg,
                smtp_client=_FakeNotifySMTP(fail=True),
                session=_FakeTelegramSession(status_code=200),
            )
        self.assertFalse(res.email_sent)
        self.assertTrue(res.telegram_sent)
        self.assertTrue(res.partial_failure)
        self.assertEqual(len(res.errors), 1)
        self.assertIn("email:", res.errors[0])

    def test_cli_staged_execution_and_failure_reporting_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.yaml"
            cfg_path.write_text(
                f"""
pipeline:
  default_mode: research-only
  checkpoint_path: {tmp_dir / 'checkpoint.json'}
  run_state_path: {tmp_dir / 'run_state.json'}
models:
  api_base: https://integrate.api.nvidia.com/v1
  fast_model: nvidia/nemotron-3.5-lightning-30b-a3b
  deep_model: nvidia/nemotron-3-ultra-550b-a55b
research:
  limits:
    max_queries: 1
    max_candidate_urls: 5
    max_model_evaluations: 5
    research_budget_minutes: 1
  query_variants:
    - "Python intern"
  sources:
    greenhouse_boards: []
storage:
  research_worksheet: NVIDIA_Research
  companies_worksheet: Companies
outreach:
  enabled: false
reporting:
  email_enabled: false
  telegram_enabled: false
""",
                encoding="utf-8",
            )
            # Stage 1: research
            rc1 = cli_main.main(["--stage", "research", "--config", str(cfg_path)])
            self.assertEqual(rc1, 0)
            self.assertTrue((tmp_dir / "checkpoint.json").exists())
            self.assertTrue((tmp_dir / "run_state.json").exists())

            # Stage 4: report with upstream failure flag still succeeds in emitting report & returns 1
            rc2 = cli_main.main(
                ["--stage", "report", "--config", str(cfg_path), "--upstream-failed"]
            )
            self.assertEqual(rc2, 1)
            state_data = (tmp_dir / "run_state.json").read_text(encoding="utf-8")
            self.assertIn('"status": "failed"', state_data)

    def test_failed_candidate_is_not_permanently_blackholed_in_seen_urls(self) -> None:
        from src.research.schema import CandidateURL, RunMetrics

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.yaml"
            ckpt_path = tmp_dir / "checkpoint.json"
            cfg_path.write_text(
                f"""
pipeline:
  default_mode: research-only
  checkpoint_path: {ckpt_path}
  run_state_path: {tmp_dir / 'run_state.json'}
research:
  limits:
    max_queries: 1
    max_candidate_urls: 5
    max_model_evaluations: 5
    research_budget_minutes: 1
  query_variants:
    - "Python intern"
  sources: {{}}
""",
                encoding="utf-8",
            )
            cfg = cli_main.load_config(cfg_path)
            cand = CandidateURL(
                url="https://job-boards.greenhouse.io/enterpret/jobs/1",
                company="Enterpret",
                source="greenhouse",
            )
            with (
                patch.object(
                    cli_main.DiscoveryEngine,
                    "discover",
                    side_effect=lambda checkpoint, deadline_monotonic=None: (
                        checkpoint.seen_urls.append(cand.url)
                        or SimpleNamespace(
                            candidates=[cand],
                            queries_executed=1,
                            next_cursor=0,
                            remaining_backlog=0,
                            stop_reason="queue_exhausted",
                            errors=[],
                        )
                    ),
                ),
                patch.object(
                    cli_main.ResearchMatcher,
                    "process_candidates",
                    return_value=SimpleNamespace(
                        records=[],
                        fetched_pages=0,
                        verified_jobs=0,
                        qualified_matches=0,
                        review_leads=0,
                        rejected_jobs=0,
                        portal_only_leads=0,
                        model_evaluations_used=1,
                        errors=["transient error"],
                    ),
                ),
            ):
                cli_main.run_research_stage(cfg, RunMetrics(run_id="r1"), ckpt_path)

            saved = cli_main.load_checkpoint(ckpt_path)
            self.assertEqual(saved.seen_urls, [])


if __name__ == "__main__":
    unittest.main()
