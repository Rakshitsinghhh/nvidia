"""CLI entrypoint for staged or full execution of the NVIDIA job research pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.config import load_config, sanitize_text
from src.outreach.sender import run_outreach
from src.reporting.notify import format_run_summary, notify_run_summary
from src.research.match import ResearchMatcher
from src.research.nvidia_client import NvidiaClient
from src.research.schema import (
    JobRecord,
    ResearchCheckpoint,
    RunMetrics,
    to_dict,
    utc_now_iso,
)
from src.research.search import DiscoveryEngine
from src.storage.sheets import SheetsRepository


def load_checkpoint(path: Path) -> ResearchCheckpoint:
    """Load durable research cursor and seen URLs from disk."""
    if not path.exists():
        return ResearchCheckpoint()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return ResearchCheckpoint(
            query_cursor=int(data.get("query_cursor", 0)),
            seen_urls=list(data.get("seen_urls", [])),
            evaluated_keys=list(data.get("evaluated_keys", [])),
            last_run_id=str(data.get("last_run_id", "")),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )
    except Exception:
        return ResearchCheckpoint()


def save_checkpoint(path: Path, checkpoint: ResearchCheckpoint) -> None:
    """Atomically write checkpoint progress to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(to_dict(checkpoint), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def load_run_state(path: Path, run_id: str, run_url: str, mode: str) -> tuple[RunMetrics, list[JobRecord]]:
    """Load inter-stage run state if present, otherwise initialize empty state."""
    if not path.exists():
        return RunMetrics(run_id=run_id, run_url=run_url, mode=mode), []
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data.get("metrics", {})
    metrics = RunMetrics(
        run_id=str(m.get("run_id", run_id)),
        run_url=str(m.get("run_url", run_url)),
        mode=str(m.get("mode", mode)),
        status=str(m.get("status", "pending")),
        started_at=str(m.get("started_at", utc_now_iso())),
        finished_at=str(m.get("finished_at", "")),
        duration_seconds=float(m.get("duration_seconds", 0.0)),
        queries_executed=int(m.get("queries_executed", 0)),
        fetched_pages=int(m.get("fetched_pages", 0)),
        verified_jobs=int(m.get("verified_jobs", 0)),
        matches=int(m.get("matches", 0)),
        review_leads=int(m.get("review_leads", 0)),
        rejected_jobs=int(m.get("rejected_jobs", 0)),
        duplicates=int(m.get("duplicates", 0)),
        rows_written=int(m.get("rows_written", 0)),
        actual_accepted_emails=int(m.get("actual_accepted_emails", 0)),
        dry_run_candidates=int(m.get("dry_run_candidates", 0)),
        portal_only_leads=int(m.get("portal_only_leads", 0)),
        remaining_backlog=int(m.get("remaining_backlog", 0)),
        model_usage=dict(m.get("model_usage", {})),
        errors=list(m.get("errors", [])),
    )
    records = [JobRecord(**rec) for rec in data.get("records", [])]
    return metrics, records


def save_run_state(path: Path, metrics: RunMetrics, records: list[JobRecord]) -> None:
    """Persist run metrics and discovered records for dependent stages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": to_dict(metrics),
        "records": [to_dict(r) for r in records],
    }
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _derive_run_identifiers() -> tuple[str, str]:
    run_id = os.environ.get("GITHUB_RUN_ID", "").strip() or f"local-{int(time.time())}"
    server = os.environ.get("GITHUB_SERVER_URL", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    run_url = f"{server}/{repo}/actions/runs/{run_id}" if server and repo else ""
    return run_id, run_url


def _finalize_status(metrics: RunMetrics, had_fatal_error: bool) -> None:
    metrics.finished_at = utc_now_iso()
    if had_fatal_error:
        metrics.status = "failed"
    elif metrics.errors:
        metrics.status = "partial_failure"
    elif metrics.verified_jobs == 0:
        metrics.status = "completed_zero_results"
    else:
        metrics.status = "completed"


def run_research_stage(
    config: dict[str, Any], metrics: RunMetrics, checkpoint_path: Path
) -> list[JobRecord]:
    """Execute bounded discovery and redacted-profile matching."""
    t0 = time.monotonic()
    checkpoint = load_checkpoint(checkpoint_path)
    budget_minutes = float(
        config.get("research", {}).get("limits", {}).get("research_budget_minutes", 20)
    )
    deadline = t0 + budget_minutes * 60.0

    discovery = DiscoveryEngine(config=config)
    disc_result = discovery.discover(checkpoint=checkpoint, deadline_monotonic=deadline)

    metrics.queries_executed = disc_result.queries_executed
    metrics.remaining_backlog = disc_result.remaining_backlog
    metrics.errors.extend(disc_result.errors)

    nvidia_client = NvidiaClient(config=config)
    matcher = ResearchMatcher(config=config, nvidia_client=nvidia_client)
    try:
        match_result = matcher.process_candidates(
            candidates=disc_result.candidates,
            checkpoint=checkpoint,
            run_id=metrics.run_id,
            deadline_monotonic=deadline,
        )
    finally:
        # Only retain URLs that were actually evaluated so failed/timed-out candidates are retried.
        checkpoint.seen_urls = list(checkpoint.evaluated_keys)
        save_checkpoint(checkpoint_path, checkpoint)

    metrics.fetched_pages = match_result.fetched_pages
    metrics.verified_jobs = match_result.verified_jobs
    metrics.matches = match_result.qualified_matches
    metrics.review_leads = match_result.review_leads
    metrics.rejected_jobs = match_result.rejected_jobs
    metrics.portal_only_leads = match_result.portal_only_leads
    metrics.model_usage = nvidia_client.usage
    metrics.errors.extend(match_result.errors)
    metrics.duration_seconds += time.monotonic() - t0
    return match_result.records


def run_persist_stage(
    config: dict[str, Any], metrics: RunMetrics, records: list[JobRecord]
) -> None:
    """Deduplicate and persist verified research records into NVIDIA_Research worksheet."""
    t0 = time.monotonic()
    repo = SheetsRepository(config=config)
    result = repo.persist_research_records(records)
    metrics.rows_written += result.rows_written
    metrics.duplicates += result.duplicates_skipped
    metrics.duration_seconds += time.monotonic() - t0


def run_outreach_stage(config: dict[str, Any], metrics: RunMetrics) -> None:
    """Run policy-gated transactional outreach (or dry-run evaluation)."""
    t0 = time.monotonic()
    repo = SheetsRepository(config=config)
    result = run_outreach(config=config, mode=metrics.mode, sheets_repo=repo)
    metrics.actual_accepted_emails += result.accepted_sent
    metrics.dry_run_candidates += result.dry_run_candidates
    metrics.errors.extend(result.errors)
    if not result.executed_live and metrics.mode == "live":
        metrics.errors.append(f"Live outreach blocked by policy: {result.policy_reason}")
    metrics.duration_seconds += time.monotonic() - t0


def run_report_stage(config: dict[str, Any], metrics: RunMetrics) -> None:
    """Print sanitized summary and attempt email + Telegram notifications."""
    notify_res = notify_run_summary(metrics=metrics, config=config)
    if notify_res.errors:
        metrics.errors.extend(notify_res.errors)
    print(format_run_summary(metrics))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NVIDIA Job Research & Outreach Pipeline")
    parser.add_argument(
        "--stage",
        choices=["research", "persist", "outreach", "report", "all"],
        default="all",
    )
    parser.add_argument(
        "--mode",
        choices=["research-only", "dry-run", "live"],
        default="",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--upstream-failed",
        action="store_true",
        help="Mark run status as failed when reporting after an upstream workflow job failed.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    pipeline_cfg = config.get("pipeline", {})
    mode = args.mode or str(pipeline_cfg.get("default_mode", "research-only"))
    checkpoint_path = Path(pipeline_cfg.get("checkpoint_path", "state/research_checkpoint.json"))
    run_state_path = Path(pipeline_cfg.get("run_state_path", "state/run_state.json"))

    run_id, run_url = _derive_run_identifiers()
    if args.stage == "research":
        metrics = RunMetrics(run_id=run_id, run_url=run_url, mode=mode)
        records: list[JobRecord] = []
    else:
        metrics, records = load_run_state(run_state_path, run_id=run_id, run_url=run_url, mode=mode)
        if args.mode:
            metrics.mode = mode

    had_fatal = args.upstream_failed
    try:
        if args.stage in ("research", "all"):
            records = run_research_stage(config, metrics, checkpoint_path)
            save_run_state(run_state_path, metrics, records)

        if args.stage in ("persist", "all"):
            run_persist_stage(config, metrics, records)
            save_run_state(run_state_path, metrics, records)

        if args.stage in ("outreach", "all"):
            if mode in ("live", "dry-run"):
                run_outreach_stage(config, metrics)
                save_run_state(run_state_path, metrics, records)
    except Exception as exc:
        had_fatal = True
        metrics.errors.append(sanitize_text(f"Stage {args.stage} fatal error: {exc}"))
        _finalize_status(metrics, had_fatal_error=True)
        save_run_state(run_state_path, metrics, records)
        if args.stage == "all":
            run_report_stage(config, metrics)
        return 1

    if args.stage in ("report", "all"):
        _finalize_status(metrics, had_fatal_error=had_fatal)
        save_run_state(run_state_path, metrics, records)
        run_report_stage(config, metrics)
        return 1 if had_fatal else 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
