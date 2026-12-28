"""Small opt-in integration test. Only previously reviewed customer-facing inputs may leave the machine."""

import argparse
import hashlib
import json
import re
import time

import httpx2
from evaluate_qa import OUT, run_one, write, session
from openrouter_quota import counter
from generation import client
from generation.errors import GenerationError
from generation.validation import PERSONAL, PRIVATE


def digest(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", required=True)
    p.add_argument("--card-only", action="store_true")
    opts = p.parse_args()
    key = client.credentials()
    reviewed = json.loads((OUT / "approved.json").read_bytes())
    cases = json.loads((OUT / "cases.json").read_bytes())
    report = dict(calls=[], model=client.MODEL)
    dest = OUT / ("live-" + str(time.time_ns()))
    dest.mkdir()
    print(dest, flush=True)
    results = []
    selected = (37,) if opts.card_only else (1, 2, 4, 5, 6, 37, 3, 7)

    def complete(messages):
        data = messages[-1]["content"]
        if (
            not (opts.live and digest(data) in reviewed)
            or PRIVATE.search(data)
            or PERSONAL.search(data)
        ):
            raise GenerationError("sensitive")
        if len(report["calls"]) >= 10:
            raise GenerationError("rate_limit")
        response, limit = client.request(messages, expected_key=key)
        u = response.usage
        item = dict(
            case=case["id"],
            id=response.id if re.fullmatch(r"gen-[A-Za-z0-9_-]{5,100}", response.id) else None,
            prompt=u.prompt_tokens,
            completion=u.completion_tokens,
            reasoning=getattr(u.completion_tokens_details, "reasoning_tokens", None),
            cost=getattr(u, "cost", None),
            finish=next(
                (
                    c.finish_reason
                    for c in response.choices
                    if c.finish_reason in client.FINISH_REASONS
                ),
                None,
            ),
            provider=(
                "Nvidia"
                if str(getattr(response, "provider", "")).lower() == "nvidia"
                else "unknown"
            ),
        )
        report["calls"].append(item)
        raw = client.final_content(response, limit)
        try:
            parsed = json.loads(raw)
            item["object"] = isinstance(parsed, dict)
            if item["object"]:
                item["shape"] = {
                    k: type(parsed.get(k)).__name__
                    for k in ("status", "claims", "unsupported_portions")
                }
                item["extra_fields"] = len(set(parsed) - set(item["shape"]))
        except ValueError:
            item["object"] = False
        return raw

    with httpx2.Client(
        headers={"Authorization": "Bearer " + key.get_secret_value(), "Cache-Control": "no-store"},
        trust_env=False,
        follow_redirects=False,
        timeout=20,
    ) as http:
        report["before"] = counter(http)
        print("free requests before", report["before"], flush=True)
        if isinstance(report["before"], dict) and report["before"].get("remaining", 10) < 10:
            raise GenerationError("rate_limit")
        with session() as search:
            for i in selected:
                if results:
                    time.sleep(3)
                case = cases[i - 1]
                row = run_one(search, case, "hybrid", complete=complete, context_k=1)
                results.append(row)
                print(case["id"], row["output"], row["correct"], len(report["calls"]), flush=True)
                write(results, dest / "answers.json")
                (dest / "requests.json").write_text(json.dumps(report, indent=2))
                if row["output"] in {
                    "authentication",
                    "provider",
                    "rate_limit",
                    "connection",
                    "timeout",
                    "unavailable",
                }:
                    break
        time.sleep(3)
        for item in report["calls"]:
            if not item["id"]:
                continue
            response = http.get(client.BASE + "/generation", params={"id": item["id"]})
            if response.status_code == 200:
                data = response.json()["data"]
                item["verified"] = bool(
                    data.get("id") == item["id"]
                    and not data.get("response_cache_source_id")
                    and data.get("native_tokens_completion") == item["completion"]
                    and data.get("total_cost") == 0
                    and re.fullmatch(
                        r"nvidia/nemotron-3\.5-lightning(?:-\d{8})?:free", data.get("model", "")
                    )
                    and data.get("provider_name", "").lower() == "nvidia"
                )
        report["after"] = counter(http)
        print("free requests after", report["after"], flush=True)
        (dest / "requests.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except GenerationError as exc:
        raise SystemExit(exc.code) from None
    except httpx2.HTTPError:
        raise SystemExit("Connection error") from None
