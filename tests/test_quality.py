"""End-to-end integration and issue regressions. Provider calls are mocked."""

from unittest.mock import Mock
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from generation import client
from generation.errors import GenerationError
from generation.pipeline import generate
from generation.validation import _eligible
from retrieval.understanding import corrected, expanded, facets
from retrieval.search import session
from support import service


def row(i):
    return list(_eligible().values())[i]


def case(q, i):
    return {"query": q, "context": {"sources": {"S1": row(i)}}}


def select(text):
    return json.dumps(
        dict(
            status="answered", claims=[dict(source_id="S1", excerpt=text)], unsupported_portions=[]
        )
    )


@pytest.mark.parametrize("word", ["FD", "RD", "UPI", "KYC", "ATM", "EMI", "CIBIL"])
def test_expansion_is_search_only(word):
    query = f"{word} PAY-ERR-502 4.25% 50,000"
    assert expanded(query).startswith(query + " ")
    assert corrected(query) == query


def test_typo_facet():
    assert corrected("fixd depoist, withdrawls 7 days?") == "fixed deposit, withdrawals 7 days?"
    printed = row(126)["source_evidence"][0]["value"]
    assert facets(printed) == [printed]
    assert len(facets("Can I cancel a payment and is there a fee?")) == 2


@pytest.mark.parametrize(
    "q,i",
    [
        ("What is the daily transaction limit for UPI payments?", 88),
        ("How much money can I send on UPI?", 88),
        ("What is the maximum amount I can deposit in a single Fixed Deposit?", 0),
        ("What is the rate for an RD?", 354),
        ("What is the limit?", 0),
        ("How many free non-partner ATM withdrawals are available?", 310),
        ("What is EMI?", 0),
        ("What is the risk level for a personal loan deviation approval?", 402),
    ],
)
def test_never_substitute_a_near_match(q, i):
    provider = Mock()
    result = generate(case(q, i), complete=provider)
    assert result.status == "insufficient_evidence" and not result.claims
    provider.assert_not_called()


@pytest.mark.parametrize(
    "q,i,j",
    [
        ("What is the minimum age for a personal loan?", 352, 3),
        ("Which citizenship is required for a personal loan?", 402, 1),
        ("What maximum FOIR applies to personal loans?", 352, 3),
        ("What is the minimum credit score for a personal loan?", 352, 2),
        ("What is the amount of free ATM withdrawals?", 171, 2),
        ("Can I cancel a completed UPI payment?", 126, 2),
    ],
)
def test_exact_but_wrong_field(q, i, j):
    provider = Mock(return_value=select(row(i)["source_evidence"][j]["value"]))
    with pytest.raises(GenerationError):
        generate(case(q, i), complete=provider)
    assert provider.call_count == 2


def test_qualifying_exclusions_stay_with_rate():
    rate = row(165)["source_evidence"][2]["value"]
    ans = generate(
        case("How much cashback do Neo purchases earn?", 165), complete=lambda _: select(rate)
    )
    assert [c.excerpt for c in ans.claims] == [rate, row(165)["source_evidence"][3]["value"]]


def test_compact_retry_and_bounds():
    c = case("How much does the Neo card cost annually?", 165)
    out = generate(c, complete=Mock(side_effect=["broken", select("@1")]))
    assert out.claims[0].excerpt == row(165)["source_evidence"][1]["value"]
    for invalid in ("@0", "@999", "@-1"):
        with pytest.raises(GenerationError):
            generate(c, complete=Mock(side_effect=["broken", select(invalid)]))


def test_grounded_acronym_requires_model_and_local_proof():
    full = row(0)["source_evidence"][0]["value"]
    model = Mock(return_value=select(full))
    result = generate(case("What is FD?", 0), complete=model)
    assert result.claims[0].text == "FD — Fixed Deposit"
    assert result.claims[0].excerpt == full and result.claims[0].page == 2
    model.assert_called_once()


def test_retrieved_primary_answers_and_partial_scope():
    with session() as engine:
        for q, needle in [
            ("Can I cancel a completed UPI payment?", "irrevocable"),
            ("What documents do I need for Video KYC?", "PAN"),
            ("What is the minimum credit score for a personal loan?", "720"),
            ("How many free ATM withdrawals can I make per month?", "5 per month"),
        ]:
            result = engine.retrieve(q)
            assert result["original_query"] == q and result["mode"] == "hybrid"

            def choose(messages):
                data = json.loads(messages[-1]["content"])["evidence"]["S1"]
                assert "Reference " not in data["statements"][0]
                return select(data["statements"][0])

            out = generate(result, complete=choose)
            assert needle in out.claims[0].text and needle in out.claims[0].excerpt
            assert out.sources[0].chunk_id == result["candidates"][0]["chunk_id"]
            if "credit score" in q:
                assert "exception approval" in out.reason
                assert not any("Underwriting Manager" in c.text for c in out.claims)
                assert any(
                    a["value"].startswith("Exception criteria:")
                    for a in result["candidates"][0]["source_evidence"]
                )
            if "ATM" in q:
                assert out.status == "partially_answered" and "Partner" in out.claims[0].text
                assert "non-partner" in out.unsupported_portions[0]


def test_streamlit_shared_pipeline_and_reset(monkeypatch):
    # Real Streamlit event loop, service, engine, validation and rendering.
    # Only external credentials and model transport are test doubles.
    monkeypatch.setattr(client, "credentials", lambda: None)
    monkeypatch.setattr(service, "settings", lambda: None)

    def choose(messages):
        payload = json.loads(messages[-1]["content"])
        evidence = payload["evidence"]
        for sid, p in evidence.items():
            for text in p["statements"]:
                if (
                    "5 per month" in text
                    or "zero interest" in text.lower()
                    or "Premature Withdrawal Permitted" in text
                ):
                    if "7 days" in payload["question"] and "zero interest" not in text.lower():
                        continue
                    return select(text).replace('"S1"', json.dumps(sid))
        pytest.fail("No matching primary statement")

    monkeypatch.setattr(client, "complete", choose)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180
    ).run()
    try:
        for q in (
            "What is FD?",
            "What happens if I close it within 7 days?",
            "How many free ATM withdrawals can I make per month?",
        ):
            app.chat_input[0].set_value(q).run()
            assert not app.exception and not app.warning
        turns = app.session_state["turns"]
        assert "Fixed Deposit" in turns[0]["answer"].claims[0].text
        assert "zero interest" in turns[1]["answer"].claims[0].text.lower()
        assert turns[2]["answer"].status == "partially_answered"
        assert len(app.table) == 0 and any("5 per month" in t.value for t in app.text)
        app.button(key="new_chat").click().run()
        assert not app.session_state["turns"]
    finally:
        service.engine.clear()
