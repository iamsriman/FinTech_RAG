"""FinTech Knowledge Assistant. Run with streamlit run app.py."""

import html
from base64 import b64encode
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import runtime_paths  # apply local thread defaults before loading numerical libraries
import streamlit as st

from generation.errors import GenerationError
from generation.validation import PERSONAL, PRIVATE
from support import service

ASSETS = ROOT / "src/support"
TOPICS = [
    ("Fixed deposits", "savings", "What happens if I close my fixed deposit within 7 days?"),
    ("UPI & payments", "swap_horiz", "Can I cancel a completed UPI payment?"),
    ("Credit cards", "credit_card", "How do I freeze a misplaced credit card?"),
    (
        "Savings accounts",
        "account_balance_wallet",
        "Is there a minimum balance for a savings account?",
    ),
    ("Personal loans", "payments", "What is the minimum credit score for a personal loan?"),
    ("KYC verification", "badge", "What documents do I need for Video KYC?"),
]
MODES = {"Hybrid": "hybrid", "Semantic": "semantic", "Hybrid + reranking": "hybrid_rerank"}
ERRORS = {
    "rate_limit": "Too many requests. Please wait a minute before trying again.",
    "retrieval": "The knowledge base is unavailable or could not be verified. Please contact support.",
    "invalid_query": "Please enter a short banking question, up to 600 characters.",
    "sensitive": "Please remove personal details, account numbers and security codes.",
    "timeout": "The assistant took too long to respond. Please try again.",
    "connection": "We couldn't reach the answer service. Please try again later.",
    "unavailable": "The answer service is temporarily unavailable. Please try again later.",
    "external_disabled": "Online answers are disabled. Please contact the administrator.",
    "configuration": "The answer service needs to be configured by the administrator.",
    "invalid_citation": "I couldn't verify the supporting sources. Try asking about one topic at a time.",
    "unsupported_claim": "I couldn't verify the proposed answer. Please ask a more specific question.",
    "token_limit": "The response was cut short. Try a shorter question.",
    "invalid_json": "The answer service returned an invalid response. Please try again.",
    "authentication": "The answer service could not authenticate. Please contact support.",
    "token_configuration": "The answer service settings need review. Please contact support.",
    "permission": "The assistant cannot access its local files. Please contact support.",
    "provider": "The answer service could not complete this request. Please try again later.",
    "empty_response": "The answer service returned an empty response. Please try again.",
}
LOGO = """<svg xmlns="http://www.w3.org/2000/svg" width="38" height="38" viewBox="0 0 40 40" aria-hidden="true">
<rect width="40" height="40" rx="11" fill="#102e49"/>
<path d="M8 16L20 9L32 16H8ZM9 30H31M12 20V26M17.4 20V26M22.6 20V26M28 20V26"
stroke="#fff" fill="none" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M8 16H32" stroke="#52dac3" stroke-width="2.4" stroke-linecap="round"/></svg>"""


def reset():
    st.session_state.turns = []
    st.session_state.pop("pending", None)


def queue(text=None):
    q = text if text is not None else st.session_state.question
    st.session_state.pending = q


def sidebar():
    with st.sidebar:
        st.button(
            "New chat",
            icon=":material/add:",
            type="primary",
            key="new_chat",
            width="stretch",
            on_click=reset,
        )
        st.html('<div class="topic-title">Banking topics</div>')
        for i, (label, icon, q) in enumerate(TOPICS):
            st.button(
                label,
                icon=f":material/{icon}:",
                key=f"topic_{i}",
                width="stretch",
                type="tertiary",
                on_click=queue,
                args=(q,),
            )
        st.divider()
        with st.expander("Advanced settings", icon=":material/tune:"):
            choice = st.selectbox("Retrieval mode", list(MODES), key="retrieval")
            st.caption("Hybrid combines keyword and semantic search. Reranking takes longer.")
    return MODES[choice]


def drawing(svg):
    data = b64encode(svg.encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


def welcome():
    art = (ASSETS / "bank.svg").read_text(encoding="utf8")
    st.html(
        f"""<section class="intro"><div><h1>How can I help<br>you today?</h1>
    <p>Ask about banking policies and services. I’ll show you the sources behind each answer.</p></div>
    {drawing(art)}</section><div class="suggest-title">Suggested questions</div>"""
    )
    for pair in ((0, 1), (2, 5)):
        for col, i in zip(st.columns(2, gap="small"), pair):
            _, icon, q = TOPICS[i]
            col.button(
                q,
                wrap=True,
                key=f"suggest_{i}",
                icon=f":material/{icon}:",
                width="stretch",
                on_click=queue,
                args=(q,),
            )


def show_answer(answer):
    if answer.search_summary:
        st.caption(answer.search_summary)
    if answer.status == "insufficient_evidence":
        st.write(
            answer.reason
            or "I couldn’t verify an answer in the retrieved passages. Which product, transaction or condition should I check?"
        )
        return
    if answer.status == "partially_answered":
        st.markdown("**Partial answer**")
    for claim in answer.claims:
        if len(claim.cells) > 3:
            st.markdown(f"**Policy details [{claim.citation}]**")
            st.table(
                [{"Field": k, "Value": v} for k, v in zip(claim.columns, claim.cells, strict=True)]
            )
        else:
            st.html(f'<div class="fact">{html.escape(claim.text)} <b>[{claim.citation}]</b></div>')
    if answer.reason:
        st.info(answer.reason)
    if answer.unsupported_portions:
        st.text("I could not verify " + " / ".join(answer.unsupported_portions))
    st.caption("Supporting evidence")
    for ref in answer.sources:
        cited = [c for c in answer.claims if c.citation == ref.number]
        pages = sorted({c.page for c in cited})
        label = ("Page " if len(pages) == 1 else "Pages ") + ", ".join(map(str, pages))
        with st.expander(f"Source [{ref.number}] · {ref.document_title}"):
            st.text(ref.section_heading)
            if ref.subsection_heading:
                st.text(ref.subsection_heading)
            details = [
                f"Section {ref.subsection_number or ref.section_number}",
                label,
                ref.faq_id,
                ref.table_id,
                ref.chunk_id,
            ]
            st.caption(" · ".join(str(v) for v in details if v))
            for claim in cited:
                st.text(f"Page {claim.page}  ·  {claim.excerpt}")


def render_turn(turn):
    with st.chat_message("user", avatar=":material/person:"):
        st.text(turn["question"])
    with st.chat_message("assistant", avatar=":material/account_balance:"):
        if "answer" in turn:
            show_answer(turn["answer"])
        else:
            st.warning(
                ERRORS.get(
                    turn["error"], "We couldn't complete your request. Please try again later."
                )
            )


def submit(question, mode):
    state = st.session_state
    if PRIVATE.search(question) or PERSONAL.search(question):
        st.warning(ERRORS["sensitive"])
        return
    if not question.strip() or len(question) > 600:
        st.warning(ERRORS["invalid_query"])
        return
    turn = {"question": question}
    previous = [t["question"] for t in state.turns if "answer" in t][-4:]
    with st.chat_message("user", avatar=":material/person:"):
        st.text(question)
    with st.chat_message("assistant", avatar=":material/account_balance:"):
        with st.spinner("Checking the banking documents and verifying sources…"):
            try:
                turn["answer"] = service.answer(question, previous, mode, state.requests)
            except GenerationError as error:
                turn["error"] = error.code
            except Exception:
                turn["error"] = "provider"
        state.turns = (state.turns + [turn])[-12:]
        if "answer" in turn:
            show_answer(turn["answer"])
        else:
            st.warning(
                ERRORS.get(
                    turn["error"], "We couldn't complete your request. Please try again later."
                )
            )


def main():
    st.set_page_config(
        page_title="FinTech Knowledge Assistant",
        page_icon=":material/account_balance:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(ASSETS / "style.css")
    state = st.session_state
    state.setdefault("turns", [])
    state.setdefault("requests", [])
    mode = sidebar()
    st.html(f'<div class="brand">{drawing(LOGO)}<strong>FinTech Knowledge Assistant</strong></div>')
    try:
        service.check_files()
    except Exception:
        st.error(ERRORS["retrieval"])
        return
    # Callbacks enqueue a single event. Consume it before doing any I/O.
    pending = state.pop("pending", None)
    if not state.turns and pending is None:
        welcome()
    for turn in state.turns:
        render_turn(turn)
    if pending is not None:
        submit(pending, mode)
    st.chat_input("Ask a banking question…", key="question", on_submit=queue, max_chars=600)
    st.html(
        '<div class="privacy">Do not share account numbers, passwords, PINs or other personal banking details.</div>'
    )


if __name__ == "__main__":
    main()
