"""One turn with optional caller-owned topic state. An empty, truncated or invalid answer shares one retry."""

from chunking.budget import Budget
from retrieval.search import session
from retrieval.conversation import standalone
from retrieval.rerank import PairTooLong

from . import client
from .errors import GenerationError, InvalidOutput
from .prompt import messages, project
from .scope import withheld
from retrieval.understanding import definition
from .schemas import parse
from .validation import INJECTION, UNRESOLVED, insufficient, checked_sources, validate


def generate(result, *, complete=None):
    if complete is None:
        complete = client.complete
    question = result["query"]
    sources = result["context"]["sources"]
    safe = checked_sources(question, sources)
    reason = withheld(question)
    if not safe:
        if UNRESOLVED.search(question):
            reason = (
                reason
                or "The relevant policy has unresolved source text or conflicting terms. I cannot confirm it."
            )
        return insufficient(
            question, reason or "I couldn’t verify a safe, consistent source for this question."
        )
    if reason:
        return insufficient(question, reason)
    sources = {sid: s for sid, s in safe.items() if project(question, s)["statements"]}
    if definition(question):
        direct = {
            sid: s
            for sid, s in sources.items()
            if "abbreviation_in_passage" in project(question, s)
        }
        sources = direct or sources
    if not sources:
        return insufficient(
            question,
            "I couldn’t find a verified expansion or definition in the retrieved policy text.",
        )
    for attempt in range(2):
        try:
            raw = complete(messages(question, sources, retry=bool(attempt)))
            proposal = parse(raw)
            return validate(proposal, question, sources)
        except InvalidOutput as error:
            client.LOG.info("OpenRouter attempt=%d validation_error=%s", attempt + 1, error.code)
            if attempt:
                raise GenerationError(error.code) from None


def ask(query, *, previous=(), engine=None, **options):
    try:
        budget = Budget() if engine is None else engine.budget
    except Exception:
        raise GenerationError("retrieval") from None
    try:
        question = standalone(query, previous, budget)
        if (
            type(options.get("context_k", 5)) is not int
            or not 1 <= options.get("context_k", 5) <= 5
        ):
            raise ValueError
    except ValueError:
        raise GenerationError("invalid_query") from None
    if INJECTION.search(question):
        return insufficient(question)
    # Fail before loading BGE or opening Chroma when remote generation is disabled.
    client.credentials()
    try:
        if engine is None:
            with session() as search:
                result = search.retrieve(question, **options)
        else:
            result = engine.retrieve(question, **options)
    except PairTooLong:
        raise GenerationError("invalid_query") from None
    except PermissionError:
        raise GenerationError("permission") from None
    except Exception:
        raise GenerationError("retrieval") from None
    try:
        answer = generate(result)
        if "candidates" in result:
            answer.search_summary = (
                f"{result['mode'].replace('_',' ').title()} search · "
                f"{len(result['candidates'])} matches · "
                f"{len(result['context']['sources'])} sources reviewed · "
                f"{result['latency_ms']:.0f} ms retrieval"
            )
        return answer
    except GenerationError:
        raise
    except Exception:
        raise GenerationError("retrieval") from None


def display(answer):
    lines = []
    if answer.status == "insufficient_evidence":
        return (
            "Answer:\nInsufficient evidence. This cannot be verified from the provided knowledge base."
            + (" " + answer.reason if answer.reason else "")
        )
    lines.append("Answer:")
    if answer.status == "partially_answered":
        lines.append("Partial answer")
    for claim in answer.claims:
        lines.append(f"{claim.text} [{claim.citation}]")
    if answer.reason:
        lines.append(answer.reason)
    if answer.unsupported_portions:
        lines.append("Insufficient evidence for: " + " / ".join(answer.unsupported_portions))
    lines.append("Sources:")
    for reference in answer.sources:
        section = reference.subsection_number or reference.section_number
        label = "Page" if len(reference.pages) == 1 else "Pages"
        selected = [c for c in answer.claims if c.citation == reference.number]
        pages = ", ".join(map(str, sorted({c.page for c in selected})))
        label = "Pages" if "," in pages else "Page"
        faq = f", {reference.faq_id}" if reference.faq_id else ""
        lines.append(
            f"Source [{reference.number}] {reference.document_title} — Section {section}{faq}, {label} {pages}."
        )
        lines.append(f"  {reference.section_heading} · {reference.chunk_id}")
        lines.extend(f"  {c.excerpt.split(' [Reference ')[0]}" for c in selected)
    return "\n".join(lines)
