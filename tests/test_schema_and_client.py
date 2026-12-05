"""Tests for schema validation, Nemotron client retries, rate limits, and fallback."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.research.nvidia_client import NvidiaClient, NvidiaClientError
from src.research.schema import (
    JobExtraction,
    MatchEvaluation,
    SHEET_COLUMNS,
    SchemaValidationError,
    validate_model_json,
)


class _FakeRateLimitError(Exception):
    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


class _FakeCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        )


def _make_fake_openai(outcomes: list[object]) -> tuple[object, _FakeCompletions]:
    completions = _FakeCompletions(outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


class SchemaAndNvidiaClientTests(unittest.TestCase):
    def test_sheet_columns_preserve_companies_contract(self) -> None:
        self.assertEqual(
            SHEET_COLUMNS[:10],
            (
                "Company",
                "Website",
                "Role",
                "Email",
                "Source",
                "Careers URL",
                "Discovered",
                "Approved",
                "Status",
                "Sent At",
            ),
        )
        self.assertEqual(len(SHEET_COLUMNS), 21)

    def test_validate_model_json_accepts_fenced_valid_extraction(self) -> None:
        payload = """```json
        {
          "company": "NVIDIA",
          "role": "Deep Learning Intern",
          "job_id": "JR12345",
          "is_open": true,
          "eligibility": "eligible",
          "eligibility_evidence": "Pursuing BS/MS in CS",
          "location": "Bengaluru, India",
          "location_evidence": "Location: Bengaluru",
          "posted_at": "2026-12-01",
          "skills_matched": ["Python", "C++", "PyTorch"],
          "skills_evidence": "Requires Python and PyTorch",
          "contact_email": "",
          "contact_evidence": "",
          "application_method": "portal",
          "summary": "ML internship in Bengaluru"
        }
        ```"""
        model = validate_model_json(JobExtraction, payload)
        self.assertEqual(model.company, "NVIDIA")
        self.assertEqual(model.job_id, "JR12345")

    def test_validate_model_json_rejects_mismatched_score_sum(self) -> None:
        bad = json.dumps(
            {
                "is_open": True,
                "eligibility": "eligible",
                "score_breakdown": {
                    "skills": 30,
                    "role_alignment": 20,
                    "eligibility": 15,
                    "location": 10,
                    "recency": 5,
                },
                "total_score": 99,
                "skills_evidence": "C++, Python",
                "role_evidence": "SWE Intern",
                "eligibility_evidence": "Students eligible",
                "location_evidence": "India",
                "recency_evidence": "Posted Dec 2026",
                "match_reasons": ["Strong match"],
                "recommended_status": "qualified",
            }
        )
        with self.assertRaises(SchemaValidationError):
            validate_model_json(MatchEvaluation, bad)

    def test_malformed_json_retries_once_and_succeeds(self) -> None:
        valid_json = json.dumps(
            {
                "company": "NVIDIA",
                "role": "Compiler Intern",
                "is_open": True,
                "eligibility": "eligible",
                "application_method": "portal",
            }
        )
        fake_openai, completions = _make_fake_openai(["not valid json {", valid_json])
        cfg = {"models": {"max_retries": 2, "enable_fallback": False}}
        client = NvidiaClient(cfg, api_key="test", client=fake_openai, sleep_fn=lambda _: None)

        result, used_model = client.complete_json(
            model=client.fast_model,
            system_prompt="sys",
            user_prompt="usr",
            schema_cls=JobExtraction,
        )
        self.assertEqual(result.role, "Compiler Intern")
        self.assertEqual(used_model, client.fast_model)
        self.assertEqual(len(completions.calls), 2)
        self.assertEqual(completions.calls[0]["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(client.usage[client.fast_model]["malformed_retries"], 1)

    def test_rate_limit_429_honors_retry_after_and_uses_configured_fallback(self) -> None:
        sleeps: list[float] = []
        valid_json = json.dumps(
            {
                "company": "NVIDIA",
                "role": "Systems Intern",
                "is_open": True,
                "eligibility": "eligible",
                "application_method": "portal",
            }
        )
        outcomes: list[object] = [
            _FakeRateLimitError(429, retry_after="4"),
            _FakeRateLimitError(503),
            valid_json,
        ]
        fake_openai, completions = _make_fake_openai(outcomes)
        cfg = {
            "models": {
                "max_retries": 1,
                "base_backoff_seconds": 1.0,
                "max_backoff_seconds": 10.0,
                "enable_fallback": True,
            }
        }
        client = NvidiaClient(
            cfg, api_key="test", client=fake_openai, sleep_fn=sleeps.append
        )
        result, used_model = client.complete_json(
            model=client.deep_model,
            system_prompt="sys",
            user_prompt="usr",
            schema_cls=JobExtraction,
        )
        self.assertEqual(result.role, "Systems Intern")
        self.assertEqual(used_model, client.fallback_model)
        self.assertEqual(len(completions.calls), 3)
        self.assertGreaterEqual(sleeps[0], 4.0)

    def test_malformed_json_twice_without_fallback_raises(self) -> None:
        fake_openai, completions = _make_fake_openai(["{bad", "{still_bad"])
        cfg = {"models": {"max_retries": 1, "enable_fallback": False}}
        client = NvidiaClient(cfg, api_key="test", client=fake_openai, sleep_fn=lambda _: None)
        with self.assertRaises(NvidiaClientError):
            client.complete_json(
                model=client.fast_model,
                system_prompt="sys",
                user_prompt="usr",
                schema_cls=JobExtraction,
            )
        self.assertEqual(len(completions.calls), 2)


if __name__ == "__main__":
    unittest.main()
