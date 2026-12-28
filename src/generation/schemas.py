"""Constrain the model to evidence selection. Only local code renders claims."""

import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from .errors import InvalidOutput

Status = Literal["answered", "partially_answered", "insufficient_evidence"]
Span = Annotated[str, StringConstraints(min_length=1, max_length=4096, pattern=r"\S")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Selection(Strict):
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$", max_length=6)
    excerpt: Span


class Proposal(Strict):
    status: Status
    claims: list[Selection] = Field(max_length=5)
    unsupported_portions: list[Span] = Field(max_length=8)

    @model_validator(mode="after")
    def check_status(self):
        if bool(self.claims) != (self.status != "insufficient_evidence"):
            raise ValueError("Missing or unexpected claims")
        if bool(self.unsupported_portions) != (self.status != "answered"):
            raise ValueError("Missing or unexpected unsupported portions")
        return self


class Claim(Selection):
    text: str
    page: int
    context: list[str]
    columns: list[str] = Field(default_factory=list)
    cells: list[str] = Field(default_factory=list)
    citation: int


class Source(Strict):
    number: int
    source_id: str
    chunk_id: str
    source_filename: str
    document_title: str
    section_number: str
    section_heading: str
    subsection_number: str | None
    subsection_heading: str | None = None
    pages: list[int]
    faq_id: str | None
    table_id: str | None


class Answer(Strict):
    status: Status
    claims: list[Claim]
    unsupported_portions: list[str]
    sources: list[Source]
    reason: str | None = None
    search_summary: str | None = None


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def parse(raw):
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise InvalidOutput("empty_response")
    try:
        if not isinstance(raw, str) or len(raw) > 32000:
            raise ValueError
        raw = raw.strip()
        if raw.startswith("```json\n") and raw.endswith("\n```"):
            raw = raw[8:-4]
        return Proposal.model_validate(json.loads(raw, object_pairs_hook=unique_object))
    except (ValidationError, ValueError, RecursionError):
        raise InvalidOutput("invalid_json") from None
