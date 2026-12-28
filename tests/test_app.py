"""UI and integration checks with strictly offline providers."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from generation import client, pipeline
from generation.errors import GenerationError
from generation.validation import _eligible, insufficient
from retrieval.search import make_context
from support import service
from support.bundle import install


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(client, "request", lambda *a, **kw: pytest.fail("Unexpected provider call"))
    monkeypatch.setattr(service, "answer", Mock(return_value=insufficient("No data")))


def start():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    ).run()
    assert not app.exception
    return app


def row(n):
    return deepcopy(list(_eligible().values())[n])


def grounded(n, index, question):
    s = row(n)
    v = s["source_evidence"][index]["value"]
    claim = v if isinstance(v, str) else " | ".join(v)
    response = json.dumps(
        dict(
            status="answered", claims=[dict(source_id="S1", excerpt=claim)], unsupported_portions=[]
        )
    )
    return pipeline.generate(
        {"query": question, "context": {"sources": {"S1": s}}}, complete=lambda _: response
    )


def test_start_suggestions_and_rerun():
    app = start()
    assert app.selectbox[0].value == "Hybrid"
    assert len(app.chat_input) == 1
    app.button(key="suggest_5").click().run()
    assert service.answer.call_args.args[2] == "hybrid"
    assert "Video KYC" in service.answer.call_args.args[0]
    assert "couldn’t verify" in app.markdown[-1].value
    app.run()
    app.selectbox[0].select("Semantic").run()
    service.answer.assert_called_once()


def test_independent_sessions_follow_up_and_new_chat():
    a, b = start(), start()
    a.chat_input[0].set_value("Is my fixed deposit locked?").run()
    a.chat_input[0].set_value("Can I close it?").run()
    assert service.answer.call_args.args[1] == ["Is my fixed deposit locked?"]
    assert len(a.session_state["turns"]) == 2
    b.run()
    assert b.session_state["turns"] == []
    a.button(key="new_chat").click().run()
    assert not a.session_state["turns"] and len(a.chat_message) == 0
    assert service.answer.call_count == 2


def test_grounded_faq_exact_excerpt():
    q = "What is the FD penalty within 7 days?"
    out = grounded(37, 1, q)
    service.answer.return_value = out
    a = start()
    a.chat_input[0].set_value(q).run()
    assert not a.exception
    assert any(out.sources[0].document_title in x.label for x in a.expander)
    assert any(out.claims[0].excerpt in t.value for t in a.text)
    assert any("Q002" in t.value for t in a.caption)
    assert not any("Risk-o-meter" in t.value for t in a.text)
    assert not out.claims[0].context


def test_exact_row_not_neighbor():
    q = "What should I do for PAY-ERR-502?"
    out = grounded(93, 2, q)
    service.answer.return_value = out
    a = start()
    a.chat_input[0].set_value(q).run()
    assert not a.exception and len(a.table) == 1
    assert any("PAY-ERR-502" in t.value for t in a.text)
    assert not any("PAY-ERR-501" in t.value for t in a.text)
    assert "Page 2" in pipeline.display(out) and "Pages 2, 3" not in pipeline.display(out)


@pytest.mark.parametrize(
    "code",
    [
        "empty_response",
        "token_limit",
        "invalid_citation",
        "rate_limit",
        "timeout",
        "unavailable",
        "provider",
        "connection",
        "invalid_json",
    ],
)
def test_safe_api_error(code):
    service.answer.side_effect = GenerationError(code)
    a = start()
    a.chat_input[0].set_value("How does KYC work?").run()
    assert not a.exception and a.warning and not a.session_state["turns"][0].get("answer")
    assert "Traceback" not in a.warning[0].value
    a.run()
    service.answer.assert_called_once()


@pytest.mark.parametrize(
    "q", ["My OTP is 928472", "Card 1234 5678 1234 5678", "My PIN is 1234", "   "]
)
def test_private_or_blank_input(q):
    a = start()
    a.chat_input[0].set_value(q).run()
    assert not a.exception and not a.session_state["turns"]
    service.answer.assert_not_called()


def test_missing_files(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "DEFAULT_STORAGE", tmp_path)
    a = start()
    assert a.error and not a.chat_input
    assert str(tmp_path) not in a.error[0].value


def test_public_request_cap():
    rates = service.Rate()
    recent = []
    for _ in range(4):
        rates.allow(recent)
    with pytest.raises(GenerationError, match="rate limit"):
        rates.allow(recent)


def test_diverse_faq_context_retains_changed_amount_and_exception():
    faq = row(126)
    duplicate = row(130)
    separate = row(88)
    for change in (" An exception applies.", " A fee of 10% applies."):
        altered = deepcopy(duplicate)
        altered["chunk_id"] = "synthetic"
        altered["source_evidence"][1]["value"] += change
        hits = [dict(s, rank=i) for i, s in enumerate((faq, duplicate, altered, separate), 1)]
        ctx = make_context(hits, 3)["sources"]
        assert [s["rank"] for s in ctx.values()] == [1, 3, 4]
        assert ctx["S1"]["source_evidence"] == faq["source_evidence"]


def test_exact_qualification_and_scope():
    out = grounded(0, 2, "What happens if I close an FD within 7 days?")
    assert row(0)["source_evidence"][0]["value"] not in pipeline.display(out)
    assert all(c.excerpt in {a["value"] for a in row(0)["source_evidence"]} for c in out.claims)
    with pytest.raises(GenerationError):
        grounded(170, 1, "When do I qualify for the grace period?")


def test_invalid_bundle(tmp_path):
    f = tmp_path / "bundle"
    f.write_bytes(b"bad")
    with pytest.raises(ValueError, match="verification"):
        install(f, "0" * 64, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_context_settings_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "ENV", tmp_path / "missing")
    token = client.host_settings.set(
        dict(
            OPENROUTER_MODEL=client.MODEL,
            OPENROUTER_BASE_URL=client.BASE,
            ALLOW_EXTERNAL_LLM="true",
            OPENROUTER_API_KEY="test-placeholder",
            OPENROUTER_MAX_TOKENS="512",
        )
    )
    try:
        assert client._settings()[1] == 512
    finally:
        client.host_settings.reset(token)
    with pytest.raises(GenerationError):
        client.credentials()


def test_mode_defaults_and_history_limit():
    import inspect
    from retrieval.search import Retriever

    assert inspect.signature(Retriever.retrieve).parameters["mode"].default == "hybrid"
    a = start()
    for n in range(13):
        a.chat_input[0].set_value(f"Question {n}").run()
    assert (
        len(a.session_state["turns"]) == 12
        and a.session_state["turns"][0]["question"] == "Question 1"
    )
