"""SSRF-safe HTTP fetcher, retry/backoff helpers, and untrusted page extractor."""

from __future__ import annotations

import ipaddress
import json
import random
import re
import socket
import time
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests

from src.research.schema import FetchedPage, utc_now_iso

try:
    from bs4 import BeautifulSoup

    HAS_BS4 = True
except ImportError:  # pragma: no cover - fallback when bs4 is absent
    BeautifulSoup = None  # type: ignore[assignment]
    HAS_BS4 = False

_TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
    }
)

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)

_EMAIL_EXTRACT_RE = re.compile(
    r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
)

_IGNORED_EMAIL_PREFIXES = ("noreply", "no-reply", "donotreply", "do-not-reply")
_IGNORED_EMAIL_DOMAINS = (
    "example.com",
    "example.org",
    "example.net",
    "sentry.io",
    "wixpress.com",
)
_IGNORED_EMAIL_TLDS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")


class UnsafeURLError(ValueError):
    """Raised when a URL violates public-network or scheme safety rules."""


class DownloadLimitError(ValueError):
    """Raised when an HTTP response exceeds configured size bounds."""


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into delay seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    if stripped.isdigit():
        return max(0.0, float(stripped))
    try:
        target_dt = parsedate_to_datetime(stripped)
        delta = target_dt.timestamp() - time.time()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def compute_backoff_delay(
    attempt: int,
    base_seconds: float = 1.0,
    max_seconds: float = 30.0,
    retry_after: float | None = None,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute bounded exponential backoff with full jitter, honoring Retry-After."""
    exp_delay = min(max_seconds, base_seconds * (2 ** max(0, attempt)))
    jittered = jitter_fn(0.5 * exp_delay, exp_delay)
    if retry_after is not None:
        return min(max_seconds, max(jittered, retry_after))
    return min(max_seconds, jittered)


def canonicalize_url(url: str) -> str:
    """Normalize a URL by stripping fragments and tracking query parameters."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _is_public_ip(ip_str: str) -> bool:
    ip_obj = ipaddress.ip_address(ip_str)
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return False
    return ip_obj.is_global


def validate_public_url(
    url: str,
    resolver: Callable[[str, int], list[Any]] | None = None,
) -> str:
    """Validate that a URL is HTTP(S) and resolves strictly to public IP addresses."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("URL must be a non-empty string")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        raise UnsafeURLError(f"Disallowed URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed")
    hostname = parsed.hostname
    if not hostname:
        raise UnsafeURLError("URL missing hostname")
    host_lower = hostname.lower().rstrip(".")
    if (
        host_lower in _BLOCKED_HOSTNAMES
        or host_lower.endswith(".local")
        or host_lower.endswith(".internal")
        or host_lower.endswith(".localhost")
    ):
        raise UnsafeURLError(f"Blocked internal hostname: {hostname}")

    # Direct IP literal check
    ip_literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip_literal = ipaddress.ip_address(host_lower)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not _is_public_ip(str(ip_literal)):
            raise UnsafeURLError(f"Blocked non-public IP literal: {hostname}")
        return url.strip()

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    resolve_fn = resolver or (lambda h, p: socket.getaddrinfo(h, p, type=socket.SOCK_STREAM))
    try:
        infos = resolve_fn(host_lower, port)
    except OSError as exc:
        raise UnsafeURLError(f"DNS resolution failed for {hostname}: {exc}") from exc

    if not infos:
        raise UnsafeURLError(f"No DNS records returned for {hostname}")

    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0].split("%")[0]
        try:
            if not _is_public_ip(ip_str):
                raise UnsafeURLError(
                    f"Hostname {hostname} resolved to non-public IP {ip_str}"
                )
        except ValueError as exc:
            raise UnsafeURLError(f"Invalid resolved IP {ip_str!r}: {exc}") from exc

    return url.strip()


class _StdlibHTMLTextExtractor(HTMLParser):
    """Minimal HTML text/title/canonical/JSON-LD extractor when BeautifulSoup is absent."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self._in_json_ld = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.json_ld_blocks: list[str] = []
        self._current_json_ld: list[str] = []
        self.canonical_href: str = ""
        self.links: list[tuple[str, str]] = []
        self._current_href: str = ""
        self._current_link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "script":
            if attr_map.get("type", "").lower() == "application/ld+json":
                self._in_json_ld = True
                self._current_json_ld = []
            else:
                self._skip_depth += 1
        elif tag_l in ("style", "noscript"):
            self._skip_depth += 1
        elif tag_l == "title":
            self._in_title = True
        elif tag_l == "link" and "canonical" in attr_map.get("rel", "").lower().split():
            if attr_map.get("href") and not self.canonical_href:
                self.canonical_href = attr_map["href"]
        elif tag_l == "a" and attr_map.get("href"):
            self._current_href = attr_map["href"]
            self._current_link_text = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script":
            if self._in_json_ld:
                self.json_ld_blocks.append("".join(self._current_json_ld))
                self._in_json_ld = False
                self._current_json_ld = []
            elif self._skip_depth > 0:
                self._skip_depth -= 1
        elif tag_l in ("style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_l == "title":
            self._in_title = False
        elif tag_l == "a" and self._current_href:
            self.links.append((self._current_href, " ".join(self._current_link_text).strip()))
            self._current_href = ""
            self._current_link_text = []

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._current_json_ld.append(data)
            return
        if self._skip_depth > 0:
            return
        stripped = data.strip()
        if not stripped:
            return
        if self._in_title:
            self.title_parts.append(stripped)
        if self._current_href:
            self._current_link_text.append(stripped)
        self.text_parts.append(stripped)


def extract_emails(text: str) -> list[str]:
    """Extract plausible public contact email addresses from page text."""
    seen: set[str] = set()
    results: list[str] = []
    for match in _EMAIL_EXTRACT_RE.findall(text):
        email = match.strip().rstrip(".,;:")
        lower = email.lower()
        local, _, domain = lower.partition("@")
        if local in _IGNORED_EMAIL_PREFIXES:
            continue
        if any(domain == d or domain.endswith("." + d) for d in _IGNORED_EMAIL_DOMAINS):
            continue
        if any(lower.endswith(ext) for ext in _IGNORED_EMAIL_TLDS):
            continue
        if lower not in seen:
            seen.add(lower)
            results.append(email)
    return results


def _find_job_posting_json_ld(blocks: list[str]) -> dict[str, Any] | None:
    for block in blocks:
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue
        candidates = payload if isinstance(payload, list) else [payload]
        for item in candidates:
            if not isinstance(item, dict):
                continue
            item_type = item.get("@type")
            if item_type == "JobPosting" or (
                isinstance(item_type, list) and "JobPosting" in item_type
            ):
                return item
            graph = item.get("@graph")
            if isinstance(graph, list):
                for node in graph:
                    if isinstance(node, dict) and node.get("@type") == "JobPosting":
                        return node
    return None


def extract_html_details(
    html: str, base_url: str
) -> tuple[str, str, str, dict[str, Any] | None, list[tuple[str, str]]]:
    """Return (title, plain_text, canonical_url, json_ld_job_posting, links)."""
    if HAS_BS4 and BeautifulSoup is not None:
        soup = BeautifulSoup(html, "lxml" if "lxml" else "html.parser")
        json_ld_blocks = [
            tag.string or ""
            for tag in soup.find_all("script", attrs={"type": "application/ld+json"})
            if tag.string
        ]
        canonical_tag = soup.find("link", rel=lambda v: v and "canonical" in v)
        canonical_href = (
            str(canonical_tag["href"])
            if canonical_tag and canonical_tag.get("href")
            else ""
        )
        links: list[tuple[str, str]] = []
        for anchor in soup.find_all("a", href=True):
            links.append((urljoin(base_url, str(anchor["href"])), anchor.get_text(" ", strip=True)))
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    else:
        parser = _StdlibHTMLTextExtractor()
        parser.feed(html)
        parser.close()
        title = " ".join(parser.title_parts).strip()
        text = "\n".join(parser.text_parts)
        canonical_href = parser.canonical_href
        json_ld_blocks = parser.json_ld_blocks
        links = [(urljoin(base_url, href), label) for href, label in parser.links]

    canonical = canonicalize_url(urljoin(base_url, canonical_href) if canonical_href else base_url)
    json_ld = _find_job_posting_json_ld(json_ld_blocks)
    return title, text, canonical, json_ld, links


def extract(page: FetchedPage, max_chars: int = 12000) -> str:
    """Format a fetched page as a bounded, untrusted-data context block for extraction."""
    trimmed = page.text[:max_chars]
    return (
        "<UNTRUSTED_JOB_PAGE_DATA>\n"
        f"SOURCE_URL: {page.canonical_url}\n"
        f"TITLE: {page.title}\n"
        f"EMAILS_OBSERVED_ON_PAGE: {', '.join(page.emails_found) if page.emails_found else 'none'}\n"
        f"CONTENT:\n{trimmed}\n"
        "</UNTRUSTED_JOB_PAGE_DATA>"
    )


class SafeFetcher:
    """SSRF-safe, size-bounded HTTP fetcher with retry/backoff and Retry-After handling."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        max_download_bytes: int = 2 * 1024 * 1024,
        max_redirects: int = 3,
        max_retries: int = 3,
        user_agent: str = "JobResearchBot/1.0 (+public-careers-research)",
        session: requests.Session | None = None,
        resolver: Callable[[str, int], list[Any]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_download_bytes = max_download_bytes
        self.max_redirects = max_redirects
        self.max_retries = max_retries
        self.user_agent = user_agent
        self.session = session or requests.Session()
        self.resolver = resolver
        self.sleep_fn = sleep_fn

    def fetch_raw(self, url: str) -> tuple[str, int, str, bytes]:
        """Fetch raw response bytes safely with redirect validation and retries."""
        current_url = validate_public_url(url, resolver=self.resolver)
        headers = {"User-Agent": self.user_agent, "Accept": "text/html,application/json,*/*;q=0.8"}

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._request_following_safe_redirects(current_url, headers)
                if resp.status_code in (429, 503) and attempt < self.max_retries:
                    retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                    delay = compute_backoff_delay(attempt, retry_after=retry_after)
                    self.sleep_fn(delay)
                    continue
                content = self._read_bounded_body(resp)
                content_type = resp.headers.get("Content-Type", "")
                return resp.url or current_url, resp.status_code, content_type, content
            except (UnsafeURLError, DownloadLimitError):
                raise
            except requests.RequestException as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                self.sleep_fn(compute_backoff_delay(attempt))

        raise RuntimeError(f"Failed to fetch {url} after retries: {last_exc}") from last_exc

    def _request_following_safe_redirects(
        self, url: str, headers: dict[str, str]
    ) -> requests.Response:
        target = url
        for _ in range(self.max_redirects + 1):
            validate_public_url(target, resolver=self.resolver)
            resp = self.session.get(
                target,
                headers=headers,
                timeout=self.timeout_seconds,
                allow_redirects=False,
                stream=True,
            )
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location", "")
                resp.close()
                if not location:
                    return resp
                target = validate_public_url(
                    urljoin(target, location), resolver=self.resolver
                )
                continue
            return resp
        raise requests.TooManyRedirects(f"Exceeded {self.max_redirects} redirects for {url}")

    def _read_bounded_body(self, resp: requests.Response) -> bytes:
        try:
            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                if int(content_length) > self.max_download_bytes:
                    raise DownloadLimitError(
                        f"Content-Length {content_length} exceeds limit {self.max_download_bytes}"
                    )
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > self.max_download_bytes:
                    raise DownloadLimitError(
                        f"Response body exceeded {self.max_download_bytes} bytes"
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            resp.close()

    def fetch_json(self, url: str) -> Any:
        """Fetch and decode JSON from a public URL."""
        _, status_code, _, raw = self.fetch_raw(url)
        if status_code >= 400:
            raise requests.HTTPError(f"HTTP {status_code} fetching JSON from {url}")
        return json.loads(raw.decode("utf-8", errors="replace"))

    def fetch(self, url: str) -> FetchedPage:
        """Fetch a job posting URL and extract sanitized text, canonical URL, and emails."""
        final_url, status_code, content_type, raw = self.fetch_raw(url)
        decoded = raw.decode("utf-8", errors="replace")
        if "application/json" in content_type.lower():
            try:
                data = json.loads(decoded)
                text = json.dumps(data, indent=2, ensure_ascii=False)
                title = str(data.get("title", "") or data.get("text", "") or "")
            except json.JSONDecodeError:
                text = decoded
                title = ""
            canonical = canonicalize_url(final_url)
            json_ld = None
        else:
            title, text, canonical, json_ld, _ = extract_html_details(decoded, final_url)
            try:
                validate_public_url(canonical, resolver=self.resolver)
            except UnsafeURLError:
                canonical = canonicalize_url(final_url)

        emails = extract_emails(text)
        return FetchedPage(
            url=url,
            canonical_url=canonical,
            status_code=status_code,
            content_type=content_type,
            title=title,
            text=text,
            emails_found=emails,
            json_ld=json_ld,
            fetched_at=utc_now_iso(),
        )


def fetch(url: str, fetcher: SafeFetcher | None = None) -> FetchedPage:
    """Top-level fetch(url) tool entry point."""
    client = fetcher or SafeFetcher()
    return client.fetch(url)
