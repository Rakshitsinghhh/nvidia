"""NVIDIA NIM OpenAI-compatible client with Pydantic JSON validation and single malformed-JSON retry."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, TypeVar

from src.config import sanitize_text
from src.research.fetch import compute_backoff_delay, parse_retry_after
from src.research.schema import SchemaValidationError, validate_model_json

try:
    from openai import APIStatusError, APITimeoutError, OpenAI, RateLimitError

    HAS_OPENAI = True
except ImportError:  # pragma: no cover - fallback when openai SDK is absent
    APIStatusError = Exception  # type: ignore[assignment,misc]
    APITimeoutError = Exception  # type: ignore[assignment,misc]
    RateLimitError = Exception  # type: ignore[assignment,misc]
    OpenAI = None  # type: ignore[assignment]
    HAS_OPENAI = False

T = TypeVar("T")


class NvidiaClientError(RuntimeError):
    """Raised when NVIDIA NIM API requests fail after bounded retries."""


def _extract_status_and_retry_after(exc: Exception) -> tuple[int | None, float | None]:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    retry_after = parse_retry_after(headers.get("Retry-After")) if headers else None
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)
    return status_code, retry_after


class NvidiaClient:
    """Wrapper around NVIDIA's OpenAI-compatible endpoint with safe retries and schema validation."""

    def __init__(
        self,
        config: dict[str, Any],
        api_key: str | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        models_cfg = config.get("models", {})
        self.api_base = str(
            models_cfg.get("api_base", "https://integrate.api.nvidia.com/v1")
        )
        self.fast_model = str(
            models_cfg.get("fast_model", "nvidia/nemotron-3.5-lightning-30b-a3b")
        )
        self.deep_model = str(
            models_cfg.get("deep_model", "nvidia/nemotron-3-ultra-550b-a55b")
        )
        self.fallback_model = str(
            models_cfg.get("fallback_model", "nvidia/nemotron-3-super-120b-a12b")
        )
        self.enable_fallback = bool(models_cfg.get("enable_fallback", False))
        self.allow_paid_fallback = bool(models_cfg.get("allow_paid_fallback", False))
        self.enable_thinking_fast = bool(models_cfg.get("enable_thinking_fast", False))
        self.enable_thinking_deep = bool(models_cfg.get("enable_thinking_deep", True))
        self.timeout_seconds = float(models_cfg.get("request_timeout_seconds", 60))
        self.max_retries = int(models_cfg.get("max_retries", 3))
        self.base_backoff_seconds = float(models_cfg.get("base_backoff_seconds", 1.5))
        self.max_backoff_seconds = float(models_cfg.get("max_backoff_seconds", 30.0))
        self.temperature = float(models_cfg.get("temperature", 0.1))
        self.max_tokens = int(models_cfg.get("max_tokens", 4096))
        self.sleep_fn = sleep_fn
        self._api_key = api_key if api_key is not None else os.environ.get("NVIDIA_API_KEY", "")
        self._client = client
        self.usage: dict[str, dict[str, int]] = {}

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not HAS_OPENAI or OpenAI is None:
            raise NvidiaClientError(
                "openai SDK is not installed; install requirements.txt before live calls"
            )
        if not self._api_key:
            raise NvidiaClientError("NVIDIA_API_KEY is not set")
        self._client = OpenAI(
            base_url=self.api_base,
            api_key=self._api_key,
            timeout=self.timeout_seconds,
            max_retries=0,  # We manage bounded retries, jitter, and Retry-After explicitly.
        )
        return self._client

    def _record_usage(
        self,
        model: str,
        *,
        calls: int = 0,
        retries: int = 0,
        malformed_retries: int = 0,
        errors: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        bucket = self.usage.setdefault(
            model,
            {
                "calls": 0,
                "retries": 0,
                "malformed_retries": 0,
                "errors": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            },
        )
        bucket["calls"] += calls
        bucket["retries"] += retries
        bucket["malformed_retries"] += malformed_retries
        bucket["errors"] += errors
        bucket["prompt_tokens"] += prompt_tokens
        bucket["completion_tokens"] += completion_tokens

    def _extra_body_for_model(self, model: str) -> dict[str, Any] | None:
        if model == self.fast_model and not self.enable_thinking_fast:
            return {"chat_template_kwargs": {"enable_thinking": False}}
        if model == self.deep_model and not self.enable_thinking_deep:
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return None

    def _chat_completion(
        self, model: str, messages: list[dict[str, str]]
    ) -> str:
        client = self._get_client()
        last_exc: Exception | None = None
        extra_body = self._extra_body_for_model(model)
        for attempt in range(self.max_retries + 1):
            try:
                self._record_usage(model, calls=1)
                # Note: Do NOT pass response_format json_schema since Ultra does not advertise structured output.
                create_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                if extra_body is not None:
                    create_kwargs["extra_body"] = extra_body
                resp = client.chat.completions.create(**create_kwargs)
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    self._record_usage(
                        model,
                        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    )
                content = resp.choices[0].message.content if resp.choices else ""
                return str(content or "")
            except Exception as exc:
                last_exc = exc
                status_code, retry_after = _extract_status_and_retry_after(exc)
                is_transient = status_code in (429, 500, 502, 503, 504) or isinstance(
                    exc, (RateLimitError, APITimeoutError, TimeoutError)
                )
                if is_transient and attempt < self.max_retries:
                    self._record_usage(model, retries=1)
                    delay = compute_backoff_delay(
                        attempt,
                        base_seconds=self.base_backoff_seconds,
                        max_seconds=self.max_backoff_seconds,
                        retry_after=retry_after,
                    )
                    self.sleep_fn(delay)
                    continue
                self._record_usage(model, errors=1)
                break

        raise NvidiaClientError(
            sanitize_text(f"NVIDIA NIM request failed on {model}: {last_exc}")
        ) from last_exc

    def complete_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
        allow_fallback: bool = True,
    ) -> tuple[T, str]:
        """Call Nemotron, validate JSON locally with Pydantic, and retry malformed JSON once."""
        models_to_try = [model]
        if (
            allow_fallback
            and self.enable_fallback
            and self.fallback_model
            and self.fallback_model != model
        ):
            models_to_try.append(self.fallback_model)

        last_err: Exception | None = None
        for active_model in models_to_try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                raw_text = self._chat_completion(active_model, messages)
            except NvidiaClientError as exc:
                last_err = exc
                continue

            try:
                return validate_model_json(schema_cls, raw_text), active_model
            except SchemaValidationError as first_err:
                # Retry malformed JSON response exactly once with explicit validation feedback.
                self._record_usage(active_model, malformed_retries=1)
                repair_messages = messages + [
                    {"role": "assistant", "content": raw_text[:4000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response failed JSON schema validation: {first_err}. "
                            "Return ONLY a valid JSON object matching the exact schema with no extra text."
                        ),
                    },
                ]
                try:
                    repaired_text = self._chat_completion(active_model, repair_messages)
                    return validate_model_json(schema_cls, repaired_text), active_model
                except (SchemaValidationError, NvidiaClientError) as second_err:
                    self._record_usage(active_model, errors=1)
                    last_err = second_err
                    continue

        raise NvidiaClientError(
            sanitize_text(f"Failed structured JSON completion: {last_err}")
        ) from last_err
