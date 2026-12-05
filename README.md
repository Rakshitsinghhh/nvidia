# NVIDIA Job Research & Outreach Pipeline

Isolated, cloud-only Python research and outreach pipeline built alongside an existing ChatGPT job automation workflow. Defaults strictly to `research-only` mode, writes to a separate `NVIDIA_Research` worksheet, and keeps real outreach disabled until 7-day evaluation, API terms verification, and owner rollout approval.

## Architecture & Repository Layout

- [`.github/workflows/nvidia-outreach.yml`](.github/workflows/nvidia-outreach.yml) — Single GitHub Actions workflow with dependent stages (`research` -> `persist` -> conditional `outreach` -> `always()` `report`), staggered 15 minutes after the existing IST schedule (`55 4,14 * * *`), minimal job-level permissions (`id-token: write` only on WIF jobs), and `research-only` dispatch default.
- [`main.py`](main.py) — Staged and full-run CLI orchestrator (`--stage {research,persist,outreach,report,all}`) with durable checkpointing and inter-stage run-state serialization.
- [`config.yaml`](config.yaml) — Pipeline limits, NVIDIA NIM model IDs, public ATS feed sources, redacted candidate skills profile, scoring weights, and safety gates.
- [`requirements.txt`](requirements.txt) — Pinned Python dependencies.
- [`src/config.py`](src/config.py) — YAML config loader and secret-redacting log sanitizer.
- [`src/research/schema.py`](src/research/schema.py) — Pydantic-validated JSON extraction/scoring models, `SHEET_COLUMNS` contract (preserving the 10 `Companies` columns + 11 new research columns), and protected-status constants.
- [`src/research/fetch.py`](src/research/fetch.py) — SSRF-safe HTTP fetcher (public-IP DNS & redirect validation, 2 MiB download cap, timeouts, `Retry-After` backoff), HTML/JSON-LD extraction, and `<UNTRUSTED_JOB_PAGE_DATA>` framing.
- [`src/research/search.py`](src/research/search.py) — Bounded discovery queue (`search(query)`) across public Greenhouse, Lever, and Ashby job feeds plus official careers pages, with query rotation and durable cursor checkpointing.
- [`src/research/nvidia_client.py`](src/research/nvidia_client.py) — OpenAI-compatible NVIDIA NIM client (`https://integrate.api.nvidia.com/v1`) with Pydantic validation, single malformed-JSON retry, `429`/`503` backoff, and configurable fallback.
- [`src/research/match.py`](src/research/match.py) — Redacted-profile matching (`skills: 40`, `role_alignment: 25`, `eligibility: 20`, `location: 10`, `recency: 5`), hard rejection of closed/ineligible roles, `review` routing for unknown eligibility or unverified contacts, and anti-fabrication email checks.
- [`src/storage/sheets.py`](src/storage/sheets.py) — Google Sheets v4 repository using Workload Identity Federation / ADC, company+job ID and canonical-URL deduplication, protected-status preservation, merge isolation (`allow_merge_to_companies: false`), and shared `Sender_Locks` transactional claiming.
- [`src/outreach/sender.py`](src/outreach/sender.py) — Policy-gated transactional SMTP sender (claims rows as `sending` before SMTP, marks uncertain delivery as `review` without auto-retry, enforces daily/run caps).
- [`src/reporting/notify.py`](src/reporting/notify.py) — Email and Telegram summary formatter/notifier distinguishing `completed_zero_results` from `failed` and `partial_failure`.
- [`tests/`](tests/) — Mocked unit test suite covering schema validation, Nemotron retries, SSRF blocking, bounded discovery, deduplication, locking, transactional outreach, reporting, and CLI staging.

## Setup Instructions

1. **Install dependencies** in Python 3.12:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Run local tests**:
   ```bash
   pytest -v
   ```
3. **Configure GitHub Actions Repository Secrets**:
   - **Required for `research-only` + Email/Telegram reporting:**
     - `NVIDIA_API_KEY` (NVIDIA NIM key; smoke-test all three models first)
     - `GMAIL_USER` and `GMAIL_APP_PASSWORD` (reuses your existing Gmail App Password setup, or generic `SMTP_HOST`/`SMTP_USER`/`SMTP_PASSWORD`/`SMTP_FROM`)
     - `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (use a fresh token if any prior token was exposed)
   - **Optional (used if/when you enable direct Google Sheets sync or outreach):**
     - `GCP_WIF_PROVIDER`, `GCP_SERVICE_ACCOUNT`, `GOOGLE_SHEETS_ID` — when omitted, `persist` automatically deduplicates and writes `state/sheets/NVIDIA_Research.csv` (cached across runs and downloadable as a workflow artifact)
     - `APPLICANT_NAME`, `PROFILE_URL`, `REPORT_EMAIL_TO`
4. **Configure target ATS feeds** in [`config.yaml`](config.yaml) under `research.sources` (`greenhouse_boards`, `lever_sites`, `ashby_boards`, `official_careers_pages`).

## Remaining Owner Actions Before Live Outreach

- Smoke-test `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3-ultra-550b-a55b`, and `nvidia/nemotron-3-super-120b-a12b` with your actual `NVIDIA_API_KEY` and confirm free-trial terms and production quota rights.
- Verify Workload Identity Federation writes to the `NVIDIA_Research` worksheet in `research-only` mode.
- Pin GitHub Actions (`actions/checkout`, `actions/setup-python`, `actions/cache`, `actions/upload-artifact`, `actions/download-artifact`, `google-github-actions/auth`) to verified full commit SHAs if required by your repo policy.
- Run both pipelines in parallel for 7 days in `research-only` / `dry-run` mode and compare precision (>=90% target on 30+ leads), zero fabricated contacts, and zero duplicate sends.
- Coordinate shared `Sender_Locks` if the existing ChatGPT repository also sends emails, then explicitly set `outreach.enabled`, `outreach.api_terms_confirmed`, `outreach.rollout_approved`, and `storage.allow_merge_to_companies` only after rollout approval.
