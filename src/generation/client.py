"""One approved free endpoint. Inspect envelope metadata without logging payloads."""

import logging
from contextvars import ContextVar
import re
from pathlib import Path

import httpx2
import openai
from dotenv import dotenv_values
from pydantic import SecretStr

from .errors import GenerationError, InvalidOutput

ENV = Path(__file__).resolve().parents[2] / ".env"
BASE = "https://openrouter.ai/api/v1"
MODEL = "nvidia/nemotron-3.5-lightning:free"
DEFAULT_MAX_TOKENS = 4096
LOG = logging.getLogger(__name__)
# SDK debug request options may contain passages. Keep CLI diagnostics allowlisted.
for _name in ("openai", "openai._base_client", "httpx2", "httpcore2"):
    logging.getLogger(_name).setLevel(logging.WARNING)
FINISH_REASONS = {
    "stop",
    "length",
    "max_tokens",
    "error",
    "content_filter",
    "tool_calls",
    "function_call",
}


# Only Streamlit sets this scoped fallback, and only in the absence of a project file.
host_settings = ContextVar("host_settings", default=None)


def _settings():
    try:
        settings = (
            dotenv_values(ENV, encoding="utf-8-sig", interpolate=False)
            if ENV.exists() or host_settings.get() is None
            else host_settings.get()
        )
    except (OSError, UnicodeError):
        raise GenerationError("configuration") from None
    if (settings.get("ALLOW_EXTERNAL_LLM") or "").strip().lower() != "true":
        raise GenerationError("external_disabled")
    if settings.get("OPENROUTER_BASE_URL") != BASE or settings.get("OPENROUTER_MODEL") != MODEL:
        raise GenerationError("configuration")
    key = (settings.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise GenerationError("missing_key")
    value = settings.get("OPENROUTER_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)) or ""
    if not re.fullmatch(r"[1-9][0-9]{0,4}", value) or int(value) > 65536:
        raise GenerationError("token_configuration")
    return SecretStr(key), int(value)


def credentials():
    return _settings()[0]


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _status(code):
    return {
        401: "authentication",
        403: "authentication",
        429: "rate_limit",
        402: "unavailable",
        404: "unavailable",
        502: "unavailable",
        503: "unavailable",
        408: "timeout",
        504: "timeout",
    }.get(code, "provider")


def final_content(result, limit):
    """Read only the final assistant message. A truncated JSON object is never accepted."""
    choices = result.choices or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    finish = getattr(choice, "finish_reason", None)
    usage = getattr(result, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    tokens = _count(getattr(usage, "completion_tokens", None))
    reasoning = _count(getattr(details, "reasoning_tokens", None))
    model_ok = result.model in (MODEL, MODEL.removesuffix(":free"))
    provider = getattr(result, "provider", None)
    # Never interpolate arbitrary response fields, prompts, error bodies or reasoning.
    LOG.info(
        "OpenRouter model=%s provider=%s choices=%d finish_reason=%s "
        "content_length=%d completion_tokens=%s reasoning_tokens=%s max_tokens=%d",
        result.model if model_ok else "unknown",
        "Nvidia" if isinstance(provider, str) and provider.lower() == "nvidia" else "unknown",
        len(choices),
        finish if finish in FINISH_REASONS else "unknown",
        len(content) if isinstance(content, str) else 0,
        tokens,
        reasoning,
        limit,
    )
    error = getattr(result, "error", None) or getattr(choice, "error", None)
    if (
        error
        or finish in ("error", "content_filter", "tool_calls", "function_call")
        or getattr(message, "refusal", None)
    ):
        code = error.get("code") if isinstance(error, dict) else None
        raise GenerationError(_status(code))
    if not model_ok:
        raise GenerationError("unavailable")
    empty = content is None or (isinstance(content, str) and not content.strip())
    if finish in ("length", "max_tokens") or (empty and tokens is not None and tokens >= limit):
        raise InvalidOutput("token_limit")
    if empty:
        raise InvalidOutput("empty_response")
    if finish != "stop" or not isinstance(content, str):
        raise GenerationError("provider")
    return content


def request(messages, *, expected_key=None):
    # Recheck permission even between an initial request and its validation retry.
    key, limit = _settings()
    if expected_key is not None and expected_key != key:
        raise GenerationError("configuration")
    try:
        with httpx2.Client(follow_redirects=False, trust_env=False, timeout=45.0) as http:
            with openai.OpenAI(
                api_key=key.get_secret_value(),
                base_url=BASE,
                max_retries=0,
                timeout=45.0,
                http_client=http,
            ) as sdk:
                result = sdk.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    temperature=0,
                    max_tokens=limit,
                    extra_body={
                        "provider": {"allow_fallbacks": False},
                        "reasoning": {"enabled": False},
                    },
                )
        return result, limit
    except GenerationError:
        raise
    except openai.APITimeoutError:
        code = "timeout"
    except openai.APIConnectionError:
        code = "connection"
    except openai.APIStatusError as error:
        code = _status(error.status_code)
    except Exception:
        # The raw exception may contain credentials, headers or provider response text.
        code = "provider"
    raise GenerationError(code)


def complete(messages):
    return final_content(*request(messages))
