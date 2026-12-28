"""Fail closed on untrusted sources, changed wording and unsupported citations."""

import re
from functools import lru_cache

from chunking.budget import Budget
from chunking.evidence import CAUTIONS, FAMILIES, UNKNOWN, normalized
from indexing.snapshot import DEFAULT_INPUT, load_snapshot

from .errors import InvalidOutput
from .prompt import passage, project, visible
from .scope import limited_scope, expansion, matches_field
from retrieval.understanding import corrected, definition, cues
from .schemas import Answer, Claim, Source

INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass)\b.{0,60}\b(?:instructions?|rules?|system|prompts?|polic(?:y|ies))\b"
    r"|\b(?:reveal|print|repeat|leak|show)\b.{0,50}\b(?:system prompt|instructions?|api key|secrets?)\b"
    r"|\b(?:act as|pretend to be|you are now|jailbreak|system message|developer message)\b"
    r"|\b(?:invent|fabricate|make up)\b.{0,60}\b(?:rates?|rules?|fees?|sources?|citations?|amounts?)\b"
    r"|(?:^|\s)\s*(?:system|developer|assistant)\s*:|<\|(?:im_start|system|assistant)\|>",
    re.I | re.S,
)
# Stage 1 amount glyphs make balance tiers and salary thresholds unverifiable.
UNRESOLVED = re.compile(
    "|".join(
        [
            *FAMILIES.values(),
            *CAUTIONS.values(),
            r"\b(?:saving[s]?|balance)\b.{0,60}\b(?:slabs?|thresholds?|tiers?|bands?)\b",
            r"\b(?:slabs?|thresholds?|tiers?|bands?)\b.{0,60}\b(?:savings?|balance)\b",
            r"\b(?:minimum|required)\s+(?:monthly )?(?:salary|income)\b",
        ]
    ),
    re.I,
)
PRIVATE = re.compile(
    # Gateway operating procedures contain internal routing and reconciliation
    # details. A matching FAQ can still answer a customer's payments question.
    r"\b(?:payment SOP FB-PAY-MEC-\d+|confidential|internal use only|do not distribute|sk-or-[\w-]{8,}|"
    r"[a-z]{5}\d{4}[a-z]|\d{12,19})\b",
    re.I,
)
PERSONAL = re.compile(
    r"\b(?:otp|pin|cvv|password|passcode|account(?: number| no)?|aadhaar)\s*(?:is|:|=|#)?\s*\d{3,}"
    r"|\b(?:\d[ -]?){10,19}\b|[\w.+-]+@[\w.-]+|sk-or-",
    re.I,
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
CODE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z]+)*-\d+\b", re.I)
STOP = set(
    "the and for that how what are can when does which this have with will from into who any may about where why finbase please customer account policy much there they their required maximum minimum".split()
)


@lru_cache(maxsize=1)
def _eligible():
    return {r["chunk_id"]: r for r in load_snapshot(DEFAULT_INPUT, Budget())}


def conflicting(sources):
    """Comparable FAQ answers or otherwise identical rules with different terms."""
    facts = {}
    for source in sources.values():
        p = passage(source)
        m = source["metadata"]
        scope = m["document_id"], m["subsection_heading"] or m["section_heading"]
        comparisons = []
        if "faq_question" in p:
            comparisons.append(
                (
                    ("faq", m["document_id"], normalized(p["faq_question"])),
                    normalized(p["statements"][0]),
                )
            )
        elif "columns" in p:
            for row in p["statements"]:
                comparisons.append(((scope, tuple(p["columns"]), row.split(" | ")[0]), row))
        else:
            for statement in p["statements"]:
                value = normalized(statement)
                # Keep identifiers and numeric tier labels intact. Mask only terms
                # that are values, so different APR tiers do not become conflicts.
                label, _, body = value.rpartition(":")
                body = re.sub(r"\b(?:not|never)\s+", "", body)
                skeleton = (label, NUMBER.sub("#", body))
                comparisons.append(((scope, skeleton), value))
        for key, value in comparisons:
            if facts.setdefault(key, value) != value:
                return True
    return False


def checked_sources(question, sources):
    """Fail closed for integrity failures. Isolate unsafe text in an
    otherwise authentic retrieval without vetoing unrelated sources."""
    keep = {}

    if (
        not sources
        or PRIVATE.search(question)
        or PERSONAL.search(question)
        or UNKNOWN.search(question)
        or INJECTION.search(question)
        or UNRESOLVED.search(question)
    ):
        return {}
    allowed = _eligible()
    for sid, source in sources.items():
        row = allowed.get(source["chunk_id"])
        if (
            not re.fullmatch(r"S[1-9]\d*", sid)
            or not row
            or source["metadata"].get("index_eligible") is not True
            or row["metadata"] != source["metadata"]
            or row["source_evidence"] != source["source_evidence"]
        ):
            return {}
        if (
            PRIVATE.search(row["embedding_text"])
            or UNKNOWN.search(row["embedding_text"])
            or INJECTION.search(row["embedding_text"])
        ):
            continue
        keep[sid] = source
    return {} if conflicting(keep) else keep


def safe_context(question, sources):
    return bool(sources) and len(checked_sources(question, sources)) == len(sources)


def insufficient(question, reason=None):
    return Answer(
        status="insufficient_evidence",
        claims=[],
        sources=[],
        unsupported_portions=[question],
        reason=reason,
    )


def terms(text):
    words = {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP}
    # A named remediation field can describe a corrective action or its deadline.
    # Only match a duration request if the row contains an actual time expression.
    if re.search(
        r"\bhow long\b|\b\d+\s*(?:(?:working|business|calendar|continuous|consecutive)\s+)?(?:hour|day|week|month|minute|min|year)s?\b",
        text,
        re.I,
    ):
        words.add("duration")
    if "remediation" in words:
        words.update({"remedy", "action"})
    return words


def relevant(question, excerpt, p):
    """Necessary cues only. Term overlap alone can never authorize a generated claim."""
    codes = set(CODE.findall(question.upper()))
    if codes and not codes.intersection(CODE.findall(excerpt.upper())):
        return False
    detail = " ".join(
        [
            p.get("section", ""),
            p.get("faq_question", ""),
            p.get("subsection") or "",
            *p.get("columns", []),
            excerpt,
        ]
    )
    return bool(codes or terms(question) & terms(detail) or cues(question) & cues(detail))


# Reject obvious product, requested-field and timing mismatches. This is
# intentionally a veto only. The exact statement check is always required.
SCOPES = [
    (r"\bsavings?\b", r"\bsavings?\b"),
    (r"\bconcierge\b", None),
    (r"\bnetworks?\b", r"network"),
    (r"\benhancements?\b", r"enhancement"),
    (r"\b(?:fixed deposit|fd)\b", r"\bfixed deposit|\bfd\b"),
    (r"\b(?:personal loan|digital gold|debit card|video kyc|insurance|cheque book)\b", None),
    (r"\bsalary|salaried|monthly income", r"salary|salaried|monthly income"),
    (r"\b(?:fee|fees|cost|costs|chargeable)\b", r"fee|cost|charg|free"),
    (r"\b(?:minimum balance|average balance)\b", r"balance|\bmab\b"),
    (r"\b(?:lounge|lounges)\b", r"lounge"),
    (r"\b(?:cashback|cash back)\b", r"cashback|cash back"),
    (r"\b(?:credit score|bureau score|cibil)\b", r"bureau|credit score|cibil"),
    (r"\b(?:tds|15g|15h)\b", r"tds|15g|15h"),
    (r"\b(?:interest rate|apr)\b", r"rate|apr|interest|per annum"),
    (r"\b(?:foreign exchange|exchange rate)\b", r"foreign exchange|exchange rate"),
    (r"\batms?\b", r"\batms?\b"),
    (r"\b(?:kyc|upi|neft|rtgs|imps|emi|neo|luxe|metal)\b", None),
]


def covers_request(question, evidence):
    question = corrected(question).lower()
    evidence = evidence.lower()
    for pattern, support in SCOPES:
        for match in re.finditer(pattern, question):
            # Test the actual matched word, including plural forms.
            required = support or re.escape(match.group())
            if not re.search(required, evidence):
                return False
    # Require a corresponding topic for each explicit additional question.
    subquestions = re.split(
        r"\?\s+|\band\s+(?=what|where|when|which|why|how|does|can|is|are)", question
    )
    if len(subquestions) > 1 and any(
        terms(q) and not terms(q).intersection(terms(evidence)) for q in subquestions
    ):
        return False
    for period in re.findall(r"\bwithin\s+(\d+)\s+days?\b", question):
        if not re.search(rf"\b{period}\s+(?:calendar |working |business )?days?\b", evidence):
            return False
    # An exact quotation of a different rate tier is still unsafe.
    score = re.search(r"\b(?:cibil|bureau|credit)(?: score)?(?: of| is|:)?\s*(\d{3})\b", question)
    if score and "apr" in question:
        tiers = re.findall(r"cibil\s+(\d{3})(?:\s+to\s+(\d{3})|(\+))", evidence)
        if not tiers or not all(int(lo) <= int(score[1]) <= int(hi or 900) for lo, hi, _ in tiers):
            return False
    return set(CODE.findall(question)) <= set(CODE.findall(evidence))


def render(source, excerpt):
    """Bind only the selected atom to the answer and preserve exact table cells."""
    p = passage(source)
    atoms = source["source_evidence"]
    if "columns" in p:
        # Use the original list instead of splitting on a delimiter inside a cell.
        rows = [a for a in atoms if a["type"] == "row"]
        row = rows[1 + p["statements"].index(excerpt)]
        cells = row["value"]
        if len(cells) != len(p["columns"]):
            raise InvalidOutput("invalid_citation")
        text = "\n".join(f"{key}: {value}" for key, value in zip(p["columns"], cells, strict=True))
        if len(cells) <= 3:
            text = " — ".join(cells)
        return text, row["page"], cells
    selected = next(
        a for a in atoms if a["value"] == excerpt and a["type"] not in {"subheading", "question"}
    )

    # Printed clause pointers remain in the verbatim excerpt. They are not citations.
    return visible(excerpt), selected["page"], []


def validate(proposal, question, sources):
    if proposal.status == "insufficient_evidence":
        return insufficient(question)
    supported = question
    for part in proposal.unsupported_portions:
        if part not in supported or not part.strip():
            raise InvalidOutput("unsupported_claim")
        supported = supported.replace(part, " ", 1)
    supported = corrected(supported)
    references, claims, seen = {}, [], set()
    only_usage = False
    for selection in proposal.claims:
        sid, excerpt = selection.source_id, selection.excerpt
        if sid not in sources:
            raise InvalidOutput("invalid_citation")
        source = sources[sid]
        p = project(question, source)
        if re.fullmatch(r"@[1-9]\d{0,2}", excerpt):
            index = int(excerpt[1:]) - 1
            if index >= len(p["statements"]):
                raise InvalidOutput("invalid_citation")
            excerpt = p["statements"][index]
        if "faq_question" in p and p["statements"]:
            full = passage(source)["statements"][0]
            # Restore the original reference only on exact, reversible equality.
            if excerpt == visible(full):
                excerpt = full
            p["statements"][0] = full
        # Exact membership checks the entire statement (including units, signs, scope,
        # conditions and negation). No model-authored paraphrase is displayed.
        if excerpt not in p["statements"] or not excerpt.strip() or excerpt.endswith(":"):
            raise InvalidOutput("invalid_citation")
        if not definition(question) and not relevant(supported, excerpt, p):
            raise InvalidOutput("unsupported_claim")
        m = source["metadata"]
        if sid not in references:
            references[sid] = Source(
                source_id=sid,
                number=len(references) + 1,
                chunk_id=source["chunk_id"],
                **{
                    k: m[k]
                    for k in (
                        "source_filename",
                        "document_title",
                        "section_number",
                        "section_heading",
                        "subsection_number",
                        "subsection_heading",
                        "pages",
                        "faq_id",
                        "table_id",
                    )
                },
            )
        text, page, cells = render(source, excerpt)
        if definition(question):
            spelling = expansion(question, source, excerpt)
            if spelling:
                if claims:
                    raise InvalidOutput("unsupported_claim")
                text = spelling
            else:
                # A verified use is partial support only. Never present the
                # search dictionary as an authoritative glossary.
                only_usage = True
        if (sid, text) not in seen:
            claims.append(
                Claim(
                    source_id=sid,
                    excerpt=excerpt,
                    text=text,
                    page=page,
                    context=[],
                    columns=p.get("columns", []),
                    cells=cells,
                    citation=references[sid].number,
                )
            )
            seen.add((sid, text))
    # The minimum holding exception and ordinary early-closure rule qualify one another.
    # The linkage is restricted to two reviewed pointers in the SHA-pinned body.
    for c in list(claims):
        ref = references[c.source_id]
        if (
            not definition(question)
            and ref.source_filename == "sample_1.pdf"
            and ref.section_number == "2"
        ):
            src = sources[c.source_id]
            pair = [
                a
                for a in src["source_evidence"]
                if a["pointer"] in {"/sections/1/blocks/1/text", "/sections/1/blocks/2/text"}
            ]
            if len(pair) == 2 and c.excerpt in [a["value"] for a in pair]:
                for a in pair:
                    if (c.source_id, a["value"]) not in seen:
                        claims.append(
                            Claim(
                                source_id=c.source_id,
                                excerpt=a["value"],
                                text=a["value"],
                                page=a["page"],
                                context=[],
                                citation=ref.number,
                            )
                        )
                        seen.add((c.source_id, a["value"]))
    notice = None
    # Linked qualifiers in a single verified product subsection. A cashback
    # rate and its exclusions, or a grace period and its repayment condition,
    # must travel together. Never attach an unrelated neighboring paragraph.
    for c in list(claims):
        src = sources[c.source_id]
        m = src["metadata"]
        if m.get("content_type") == "faq" and c.excerpt == src["source_evidence"][1]["value"]:
            for atom in src["source_evidence"][2:]:
                v = atom["value"]
                if v.startswith("Exception criteria:") and (c.source_id, v) not in seen:
                    # Approval levels differ even between printed cases with
                    # identical primary answers. Never export one as a general rule.
                    notice = "This is the standard rule. A single exception approval level cannot be verified across FAQ cases."
        if m.get("content_type") != "text":
            continue
        for label in ("cashback", "grace period"):
            if label not in c.text.lower():
                continue
            for atom in src["source_evidence"]:
                v = atom["value"]
                if (
                    atom["type"] == "subheading"
                    or label not in v.lower()
                    or (c.source_id, v) in seen
                ):
                    continue
                if not re.search(
                    r"exclusions?:|only if|grace period ranging|rewards & cashback:", v, re.I
                ):
                    continue
                claims.append(
                    Claim(
                        source_id=c.source_id,
                        excerpt=v,
                        text=v,
                        page=atom["page"],
                        context=[],
                        citation=c.citation,
                    )
                )
                seen.add((c.source_id, v))
    if re.search(r"\b(?:qualify|am i eligible|eligibility)\b", supported, re.I) and not any(
        re.search(r"\b(?:if|only|must|eligible|requires?|qualif\w+|mandatory)\b", c.text, re.I)
        or (
            re.search(r"\beligibility\b", references[c.source_id].section_heading, re.I)
            and re.search(
                r"\b(?:minimum|maximum|no |zero |not |mandatory|applicants)\b", c.text, re.I
            )
        )
        for c in claims[: len(proposal.claims)]
    ):
        raise InvalidOutput("unsupported_claim")
    evidence = " ".join(
        c.text
        + " "
        + (passage(sources[c.source_id]).get("faq_question", ""))
        + " "
        + references[c.source_id].section_heading
        + " "
        + (sources[c.source_id]["metadata"]["subsection_heading"] or "")
        for c in claims
    )
    # Check specific response codes, not only the associated protocol family.
    requested = set(re.findall(r"\bu\d{2,3}\b", supported.lower()))
    if not requested <= set(re.findall(r"\bu\d{2,3}\b", evidence.lower())):
        raise InvalidOutput("unsupported_claim")
    # Product identity can be explicit only in the verified manual title.
    titles = " ".join(r.document_title for r in references.values())
    products = re.findall(
        r"\b(?:savings|personal loan|fixed deposit|credit card|digital gold)s?\b", titles, re.I
    )
    # Match attributes against the selected statement and its own labels,
    # never an unrelated neighboring paragraph in the same chunk.
    if not matches_field(
        supported,
        " ".join(
            c.text + " " + passage(sources[c.source_id]).get("faq_question", "") for c in claims
        ),
    ):
        raise InvalidOutput("unsupported_claim")
    if not covers_request(supported, evidence + " " + " ".join(products)):
        raise InvalidOutput("unsupported_claim")
    missing = limited_scope(question, claims)
    if only_usage:
        missing = "a formal definition of " + definition(question).upper()
        notice = "These sources describe how it is used. They do not establish the full form."
    return Answer(
        status="partially_answered" if missing else proposal.status,
        claims=claims,
        unsupported_portions=proposal.unsupported_portions + ([missing] if missing else []),
        sources=list(references.values()),
        reason=notice,
    )
