"""One pinned Google AI model. Never transmit keys, prompts or model text to logs."""
import logging
import httpx2
from google import genai
from google.genai import errors, types

from .errors import GenerationError, InvalidOutput
from .schemas import Proposal

MODEL = "gemini-3.8-flash"
BASE = "https://generativelanguage.googleapis.com"
LOG = logging.getLogger("generation.client")
for name in ("google.genai","google_genai","httpx2","httpcore2"):
    logging.getLogger(name).setLevel(logging.WARNING)


def sdk(key):
    return genai.Client(
        api_key=key.get_secret_value(),
        enterprise=False,
        http_options=types.HttpOptions(
            base_url=BASE,api_version="v1beta",timeout=45000,
            client_args={"trust_env":False,"follow_redirects":False},
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def invoke(key, operation):
    try:
        with sdk(key) as connection:
            return operation(connection)
    except errors.APIError as exc:
        code={401:"authentication",403:"authentication",404:"unavailable",408:"timeout",
            429:"rate_limit",502:"unavailable",503:"unavailable",504:"timeout"}.get(exc.code,"provider")
        if exc.code==400:
            code="authentication" if "API_KEY" in str(exc.details).upper() else "invalid_request"
        LOG.info("Gemini request failed with status %s",exc.code)
    except (httpx2.TimeoutException, TimeoutError):
        code="timeout"
    except (httpx2.RequestError, OSError):
        code="connection"
    except Exception:
        code="provider"
    raise GenerationError(code) from None


def verify(key):
    info=invoke(key,lambda c:c.models.get(model=MODEL))
    if info.name not in {MODEL,"models/"+MODEL} or "generateContent" not in (info.supported_actions or []):
        raise GenerationError("unavailable")
    return dict(model=MODEL,generate_content=True,input_limit=info.input_token_limit,output_limit=info.output_token_limit)


def request(messages,key,limit):
    config=types.GenerateContentConfig(
        system_instruction=messages[0]["content"],
        response_mime_type="application/json",
        response_json_schema=Proposal.model_json_schema(),
        max_output_tokens=limit,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    return invoke(key,lambda c:c.models.generate_content(model=MODEL,contents=messages[1]["content"],config=config))


def final_content(response):
    choices=response.candidates or []
    candidate=choices[0] if choices else None
    finish=getattr(candidate,"finish_reason",None)
    reason=getattr(finish,"value",finish)
    parts=getattr(getattr(candidate,"content",None),"parts",None) or []
    text="".join(p.text for p in parts if not p.thought and p.text)
    usage=response.usage_metadata
    LOG.info("Gemini model=%s choices=%d finish=%s content_length=%d output_tokens=%s reasoning_tokens=%s",
        MODEL,len(choices),reason if reason in ("STOP","MAX_TOKENS","SAFETY") else "other",
        len(text),getattr(usage,"candidates_token_count",None),getattr(usage,"thoughts_token_count",None))
    if reason=="MAX_TOKENS":
        raise InvalidOutput("token_limit")
    if getattr(response.prompt_feedback,"block_reason",None) or reason in ("SAFETY","BLOCKLIST","PROHIBITED_CONTENT","RECITATION","SPII"):
        raise GenerationError("blocked")
    if not text.strip():
        raise InvalidOutput("empty_response")
    if len(choices)!=1 or reason!="STOP":
        raise GenerationError("provider")
    return text
