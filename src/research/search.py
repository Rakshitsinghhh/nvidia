"""Bounded discovery engine using public ATS feeds (Greenhouse, Lever, Ashby) and official careers pages."""

from __future__ import annotations

import html
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urljoin

from src.research.fetch import (
    SafeFetcher,
    UnsafeURLError,
    canonicalize_url,
    extract_emails,
    extract_html_details,
    validate_public_url,
)
from src.research.schema import CandidateURL, ResearchCheckpoint, utc_now_iso

_TAG_STRIP_RE = re.compile(r"<[^>]+>")


_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|staff|principal|director|vp|vice president|head of|manager|distinguished|fellow)\b",
    re.IGNORECASE,
)


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    return re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", unescaped)).strip()


def _is_obviously_senior(title: str) -> bool:
    """Filter out obvious senior/leadership roles before spending LLM evaluation budget."""
    return bool(_SENIOR_TITLE_RE.search(title))


def _matches_query(text: str, query: str) -> bool:
    """Match query keywords with word boundaries against job title/location/text."""
    tokens = [tok.lower() for tok in re.split(r"[\s,/+-]+", query) if len(tok) >= 2]
    if not tokens:
        return True
    haystack = text.lower()
    hits = sum(
        1 for tok in tokens if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", haystack)
    )
    # Require at least one token for 1-2 word queries, or 2+ distinct word hits for longer queries.
    min_hits = 1 if len(tokens) <= 2 else 2
    return hits >= min_hits


def _extract_greenhouse_candidates(
    payload: dict[str, Any], board_cfg: dict[str, Any], query: str
) -> list[CandidateURL]:
    company = str(board_cfg.get("company", board_cfg.get("board_token", "")))
    careers_url = str(board_cfg.get("careers_url", ""))
    website = str(board_cfg.get("website", ""))
    candidates: list[CandidateURL] = []
    for job in payload.get("jobs", []) or []:
        if not isinstance(job, dict):
            continue
        title = str(job.get("title", "")).strip()
        abs_url = str(job.get("absolute_url", "")).strip()
        if not title or not abs_url or _is_obviously_senior(title):
            continue
        loc_obj = job.get("location") or {}
        location = str(loc_obj.get("name", "") if isinstance(loc_obj, dict) else loc_obj)
        content_text = _strip_html(str(job.get("content", "")))
        combined = f"{title} {location} {content_text}"
        if not _matches_query(combined, query):
            continue
        emails = extract_emails(content_text)
        candidates.append(
            CandidateURL(
                url=canonicalize_url(abs_url),
                company=company,
                source="greenhouse",
                careers_url=careers_url,
                website=website,
                job_id=str(job.get("id", "")),
                title_hint=title,
                location_hint=location,
                posted_at=str(job.get("updated_at", "") or job.get("first_published", "")),
                query=query,
                prefetched_text=content_text[:10000],
                prefetched_email=emails[0] if emails else "",
            )
        )
    return candidates


def _extract_lever_candidates(
    payload: list[Any], site_cfg: dict[str, Any], query: str
) -> list[CandidateURL]:
    company = str(site_cfg.get("company", site_cfg.get("site", "")))
    careers_url = str(site_cfg.get("careers_url", ""))
    website = str(site_cfg.get("website", ""))
    candidates: list[CandidateURL] = []
    for job in payload:
        if not isinstance(job, dict):
            continue
        title = str(job.get("text", "")).strip()
        hosted_url = str(job.get("hostedUrl", "") or job.get("applyUrl", "")).strip()
        if not title or not hosted_url or _is_obviously_senior(title):
            continue
        categories = job.get("categories") or {}
        location = str(categories.get("location", "")) if isinstance(categories, dict) else ""
        desc = _strip_html(
            str(job.get("descriptionPlain", "") or job.get("description", ""))
        )
        combined = f"{title} {location} {desc}"
        if not _matches_query(combined, query):
            continue
        emails = extract_emails(desc)
        candidates.append(
            CandidateURL(
                url=canonicalize_url(hosted_url),
                company=company,
                source="lever",
                careers_url=careers_url,
                website=website,
                job_id=str(job.get("id", "")),
                title_hint=title,
                location_hint=location,
                posted_at=str(job.get("createdAt", "")),
                query=query,
                prefetched_text=desc[:10000],
                prefetched_email=emails[0] if emails else "",
            )
        )
    return candidates


def _extract_ashby_candidates(
    payload: dict[str, Any], board_cfg: dict[str, Any], query: str
) -> list[CandidateURL]:
    company = str(board_cfg.get("company", board_cfg.get("board_name", "")))
    careers_url = str(board_cfg.get("careers_url", ""))
    website = str(board_cfg.get("website", ""))
    candidates: list[CandidateURL] = []
    for job in payload.get("jobs", []) or []:
        if not isinstance(job, dict):
            continue
        if job.get("isListed") is False:
            continue
        title = str(job.get("title", "")).strip()
        job_url = str(job.get("jobUrl", "") or job.get("applyUrl", "")).strip()
        if not title or not job_url or _is_obviously_senior(title):
            continue
        location = str(job.get("location", "") or "")
        desc = _strip_html(
            str(job.get("descriptionPlain", "") or job.get("descriptionHtml", ""))
        )
        combined = f"{title} {location} {desc}"
        if not _matches_query(combined, query):
            continue
        emails = extract_emails(desc)
        candidates.append(
            CandidateURL(
                url=canonicalize_url(job_url),
                company=company,
                source="ashby",
                careers_url=careers_url,
                website=website,
                job_id=str(job.get("id", "")),
                title_hint=title,
                location_hint=location,
                posted_at=str(job.get("publishedAt", "")),
                query=query,
                prefetched_text=desc[:10000],
                prefetched_email=emails[0] if emails else "",
            )
        )
    return candidates


def _extract_official_careers_candidates(
    html_body: str, page_cfg: dict[str, Any], query: str
) -> list[CandidateURL]:
    company = str(page_cfg.get("company", "")).strip() or "Unknown"
    base_url = str(page_cfg.get("url", "")).strip()
    website = str(page_cfg.get("website", base_url))
    _, _, _, json_ld, links = extract_html_details(html_body, base_url)
    candidates: list[CandidateURL] = []

    if json_ld:
        title = str(json_ld.get("title", "")).strip()
        url = str(json_ld.get("url", base_url)).strip()
        desc = _strip_html(str(json_ld.get("description", "")))
        if title and _matches_query(f"{title} {desc}", query):
            candidates.append(
                CandidateURL(
                    url=canonicalize_url(url),
                    company=company,
                    source="official_careers",
                    careers_url=base_url,
                    website=website,
                    job_id=str(json_ld.get("identifier", "")),
                    title_hint=title,
                    posted_at=str(json_ld.get("datePosted", "")),
                    query=query,
                )
            )

    for href, label in links:
        if not label or not href:
            continue
        full_url = urljoin(base_url, href)
        try:
            validate_public_url(full_url)
        except UnsafeURLError:
            continue
        if _matches_query(label, query) and any(
            kw in full_url.lower()
            for kw in ("job", "career", "position", "opening", "intern", "apply", "requisition")
        ):
            candidates.append(
                CandidateURL(
                    url=canonicalize_url(full_url),
                    company=company,
                    source="official_careers",
                    careers_url=base_url,
                    website=website,
                    title_hint=label,
                    query=query,
                )
            )
    return candidates


@dataclass
class DiscoveryResult:
    """Output of a bounded discovery pass."""

    candidates: list[CandidateURL]
    queries_executed: int
    next_cursor: int
    remaining_backlog: int
    stop_reason: str
    errors: list[str]


class DiscoveryEngine:
    """Bounded discovery queue across public ATS feeds and official company careers pages."""

    def __init__(
        self,
        config: dict[str, Any],
        fetcher: SafeFetcher | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        fetch_cfg = config.get("research", {}).get("fetch", {})
        self.fetcher = fetcher or SafeFetcher(
            timeout_seconds=float(fetch_cfg.get("timeout_seconds", 15)),
            max_download_bytes=int(fetch_cfg.get("max_download_bytes", 2 * 1024 * 1024)),
            max_redirects=int(fetch_cfg.get("max_redirects", 3)),
            max_retries=int(fetch_cfg.get("max_retries", 3)),
            user_agent=str(fetch_cfg.get("user_agent", "JobResearchBot/1.0")),
        )
        self.clock_fn = clock_fn
        self._feed_cache: dict[str, Any] = {}
        self._feed_errors: dict[str, Exception] = {}

    def _fetch_board_once(self, cache_key: str, url: str, expect_json: bool = True) -> Any:
        if cache_key in self._feed_errors:
            return None
        if cache_key in self._feed_cache:
            return self._feed_cache[cache_key]
        try:
            if expect_json:
                data = self.fetcher.fetch_json(url)
            else:
                _, status, _, raw = self.fetcher.fetch_raw(url)
                if status >= 400:
                    raise RuntimeError(f"HTTP {status} for {url}")
                data = raw.decode("utf-8", errors="replace")
        except Exception as exc:
            self._feed_errors[cache_key] = exc
            raise
        self._feed_cache[cache_key] = data
        return data

    def search(self, query: str) -> tuple[list[CandidateURL], list[str]]:
        """Execute search(query) over configured public ATS feeds and official careers pages."""
        sources = self.config.get("research", {}).get("sources", {})
        results: list[CandidateURL] = []
        errors: list[str] = []

        for board in sources.get("greenhouse_boards", []) or []:
            token = str(board.get("board_token", "")).strip()
            if not token:
                continue
            # Omit ?content=true so large boards stay lightweight; ResearchMatcher fetches matched job URLs.
            url = f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
            try:
                payload = self._fetch_board_once(f"gh:{token}", url, expect_json=True)
                if isinstance(payload, dict):
                    results.extend(_extract_greenhouse_candidates(payload, board, query))
            except Exception as exc:
                errors.append(f"greenhouse:{token}: {exc}")

        for site_cfg in sources.get("lever_sites", []) or []:
            site = str(site_cfg.get("site", "")).strip()
            if not site:
                continue
            url = f"https://api.lever.co/v0/postings/{site}?mode=json"
            try:
                payload = self._fetch_board_once(f"lever:{site}", url, expect_json=True)
                if isinstance(payload, list):
                    results.extend(_extract_lever_candidates(payload, site_cfg, query))
            except Exception as exc:
                errors.append(f"lever:{site}: {exc}")

        for ashby_cfg in sources.get("ashby_boards", []) or []:
            board_name = str(ashby_cfg.get("board_name", "")).strip()
            if not board_name:
                continue
            url = f"https://api.ashbyhq.com/posting-api/job-board/{board_name}"
            try:
                payload = self._fetch_board_once(f"ashby:{board_name}", url, expect_json=True)
                if isinstance(payload, dict):
                    results.extend(_extract_ashby_candidates(payload, ashby_cfg, query))
            except Exception as exc:
                errors.append(f"ashby:{board_name}: {exc}")

        for page_cfg in sources.get("official_careers_pages", []) or []:
            page_url = str(page_cfg.get("url", "")).strip()
            if not page_url:
                continue
            try:
                html_body = self._fetch_board_once(
                    f"official:{page_url}", page_url, expect_json=False
                )
                if isinstance(html_body, str):
                    results.extend(
                        _extract_official_careers_candidates(html_body, page_cfg, query)
                    )
            except Exception as exc:
                errors.append(f"official:{page_url}: {exc}")

        return results, errors

    def discover(
        self,
        checkpoint: ResearchCheckpoint,
        deadline_monotonic: float | None = None,
    ) -> DiscoveryResult:
        """Run bounded query rotation with durable cursor and URL deduplication."""
        research_cfg = self.config.get("research", {})
        limits = research_cfg.get("limits", {})
        max_queries = int(limits.get("max_queries", 30))
        max_urls = int(limits.get("max_candidate_urls", 100))
        budget_seconds = float(limits.get("research_budget_minutes", 20)) * 60.0
        deadline = deadline_monotonic or (self.clock_fn() + budget_seconds)

        queries = [str(q).strip() for q in (research_cfg.get("query_variants", []) or []) if str(q).strip()]
        if not queries:
            return DiscoveryResult(
                candidates=[],
                queries_executed=0,
                next_cursor=0,
                remaining_backlog=0,
                stop_reason="queue_exhausted",
                errors=["No query_variants configured"],
            )

        total_queries = len(queries)
        start_cursor = checkpoint.query_cursor % total_queries
        rotated_indices = [
            (start_cursor + offset) % total_queries
            for offset in range(min(max_queries, total_queries))
        ]
        queue = deque(rotated_indices)

        seen_urls = set(checkpoint.seen_urls)
        collected: list[CandidateURL] = []
        errors: list[str] = []
        queries_executed = 0
        stop_reason = "queue_exhausted"
        last_cursor = start_cursor

        while queue:
            if self.clock_fn() >= deadline:
                stop_reason = "deadline_reached"
                break
            if queries_executed >= max_queries:
                stop_reason = "query_quota_reached"
                break
            if len(collected) >= max_urls:
                stop_reason = "url_quota_reached"
                break

            idx = queue.popleft()
            query = queries[idx]
            queries_executed += 1
            last_cursor = (idx + 1) % total_queries

            found, query_errors = self.search(query)
            errors.extend(query_errors)
            for item in found:
                if len(collected) >= max_urls:
                    stop_reason = "url_quota_reached"
                    break
                canon = canonicalize_url(item.url)
                if canon in seen_urls:
                    continue
                seen_urls.add(canon)
                collected.append(item)

        checkpoint.query_cursor = last_cursor
        checkpoint.seen_urls = sorted(seen_urls)
        checkpoint.updated_at = utc_now_iso()

        return DiscoveryResult(
            candidates=collected,
            queries_executed=queries_executed,
            next_cursor=last_cursor,
            remaining_backlog=len(queue),
            stop_reason=stop_reason,
            errors=errors,
        )


def search(
    query: str, config: dict[str, Any], fetcher: SafeFetcher | None = None
) -> list[CandidateURL]:
    """Top-level search(query) tool entry point."""
    engine = DiscoveryEngine(config=config, fetcher=fetcher)
    candidates, _ = engine.search(query)
    return candidates
