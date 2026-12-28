"""Two public, invented probes. Never read corpus data or print provider payloads."""

import json
import argparse
import os
import re
import secrets
import sys
import time
from pathlib import Path

import httpx2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generation import client
from generation.errors import GenerationError
from generation.prompt import messages
from generation.schemas import parse
from generation.validation import validate


def numeric(value):
    return value if type(value) in (int, float) and 0 <= value < 1e12 else None


def probe(http, key, kind):
    supported = kind != "unsupported"
    name = "Beacon" + secrets.token_hex(6)
    fact = f"The {name} lantern glows violet."
    q = f"What {'color' if supported else 'weight'} is the {name} lantern?"
    source = {
        "chunk_id": "invented",
        "source_evidence": [{"type": "paragraph", "value": fact, "page": 1}],
        "metadata": dict(
            document_title="Invented test",
            source_filename="invented",
            section_number="1",
            section_heading="Lantern",
            subsection_heading=None,
            subsection_number=None,
            pages=[1],
            faq_id=None,
            table_id=None,
        ),
    }
    if kind == "table":
        q = f"What color is listed for {name}?"
        fact = f"{name} | Violet"
        source["source_evidence"] = [
            dict(type="row", value=v, page=1) for v in (["Lamp", "Color"], [name, "Violet"])
        ]
    elif kind == "faq":
        source["source_evidence"].insert(0, dict(type="question", value=q, page=1))
    elif kind == "followup":
        from retrieval.conversation import standalone
        from chunking.budget import Budget

        q = standalone("What color is it?", ["I have a virtual debit card."], Budget())
        fact = f"The fictional {name} virtual debit card is violet."
        source["source_evidence"][0]["value"] = fact
    sources = {"S1": source}
    start = time.perf_counter()
    result, limit = client.request(messages(q, sources), expected_key=key)
    ms = round((time.perf_counter() - start) * 1000)
    gid = result.id
    if not re.fullmatch(r"gen-[a-zA-Z0-9_-]{5,100}", gid):
        raise GenerationError("provider")
    u = result.usage
    item = {
        "id": gid,
        "case": kind,
        "model": result.model if result.model in (client.MODEL, client.MODEL[:-5]) else "unknown",
        "provider": (
            "Nvidia" if str(getattr(result, "provider", "")).lower() == "nvidia" else "unknown"
        ),
        "ms": ms,
        "expected": "answered" if supported else "insufficient_evidence",
        "finish": next(
            (c.finish_reason for c in result.choices if c.finish_reason in client.FINISH_REASONS),
            None,
        ),
        "prompt": numeric(u.prompt_tokens),
        "completion": numeric(u.completion_tokens),
        "reasoning": numeric(getattr(u.completion_tokens_details, "reasoning_tokens", None)),
        "cached": numeric(getattr(u.prompt_tokens_details, "cached_tokens", None)),
        "cost": numeric(getattr(u, "cost", None)),
    }
    try:
        answer = validate(parse(client.final_content(result, limit)), q, sources)
        item["status"] = answer.status
        item["correct"] = answer.status == item["expected"] and (
            not supported
            or (
                len(answer.claims) == 1
                and answer.claims[0].excerpt == fact
                and answer.sources[0].source_id == "S1"
            )
        )
    except GenerationError as exc:
        item.update(status=exc.code, correct=False)
    for delay in (2, 4, 6):
        time.sleep(delay)
        check = http.get(client.BASE + "/generation", params={"id": gid})
        item["lookup_http"] = check.status_code
        if check.status_code != 404:
            break
    if check.status_code == 200:
        d = check.json()["data"]
        resolved = d.get("model") or ""
        valid_model = bool(
            re.fullmatch(r"nvidia/nemotron-3\.5-lightning(?:-\d{8})?:free", resolved)
        )
        item.update(
            lookup_model=resolved if valid_model else "unknown",
            verified=d.get("id") == gid
            and valid_model
            and not d.get("response_cache_source_id")
            and d.get("native_tokens_completion") == item["completion"]
            and d.get("provider_name", "").lower() == "nvidia",
            lookup_cost=numeric(d.get("total_cost")),
            lookup_completion=numeric(d.get("native_tokens_completion")),
        )
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--structures", action="store_true", help="Only synthetic table, FAQ and follow-up"
    )
    kinds = (
        ("table", "faq", "followup") if parser.parse_args().structures else ("text", "unsupported")
    )
    key, limit = client._settings()
    report = {
        "limit": limit,
        "process_vars_present": [
            k
            for k in (
                "OPENROUTER_API_KEY",
                "ALLOW_EXTERNAL_LLM",
                "OPENROUTER_MODEL",
                "OPENROUTER_MAX_TOKENS",
                "OPENROUTER_BASE_URL",
            )
            if k in os.environ
        ],
        "results": [],
    }
    with httpx2.Client(
        headers={"Authorization": "Bearer " + key.get_secret_value(), "Cache-Control": "no-store"},
        trust_env=False,
        follow_redirects=False,
        timeout=20,
    ) as http:

        def stats():
            response = http.get(client.BASE + "/key", params={"_": secrets.token_hex(6)})
            response.raise_for_status()
            data = response.json()["data"]
            counter = data.get("free_model_daily_requests")
            if isinstance(counter, dict):
                counter = {k: numeric(counter.get(k)) for k in ("used", "limit", "remaining")}
            else:
                counter = numeric(counter)
            return data.get("label"), counter

        label, report["before"] = stats()
        if not isinstance(report["before"], dict) or (report["before"]["remaining"] or 0) < len(
            kinds
        ):
            raise GenerationError("rate_limit")
        try:
            for kind in kinds:
                item = probe(http, key, kind)
                report["results"].append(item)
                if not item.get("verified") or item["cost"] != 0 or item["lookup_cost"] != 0:
                    break
        except GenerationError as exc:
            report["error"] = exc.code
        finally:
            after, report["after"] = stats()
            report["same_nonempty_label"] = bool(label and label == after)
            print(json.dumps(report, indent=2))
        return int(
            len(report["results"]) != len(kinds)
            or not report["same_nonempty_label"]
            or not all(
                r.get("verified") and r["correct"] and r["lookup_cost"] == 0
                for r in report["results"]
            )
        )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GenerationError as exc:
        sys.exit(str(exc))
    except Exception:
        sys.exit("Verification failed. Check connectivity, account access and response metadata.")
