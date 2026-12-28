"""Explicit browser response fields. Reject incompatible RAG versions without echoing data."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError

ID = r"^[a-z0-9][a-z0-9_-]{0,79}$"
DocumentID = Annotated[str, Field(pattern=ID)]
Version = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]


class Document(BaseModel):
    doc_id: DocumentID
    chunks: int
    version: Version


class Library(BaseModel):
    retrieval: str
    documents: list[Document]


class Passage(BaseModel):
    doc_id: DocumentID
    version: Version
    page: int


class Evidence(Passage):
    text: str
    region: str | None


class Source(Passage):
    n: int
    evidence_id: UUID
    score: float
    snippet: str
    cited: bool


class Claim(BaseModel):
    text: str
    citations: list[int]
    invalid_citations: list[str]
    missing_citation: bool
    supported_by: list[int]
    conflicting_sources: list[int]
    unverified_numbers: list[str]


class Metrics(BaseModel):
    citation_precision: float | None
    citation_recall: float | None
    citation_coverage: float | None


class Grounding(BaseModel):
    status: Literal["supported", "needs_review", "abstained"]
    claims: list[Claim]
    metrics: Metrics


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    grounding: Grounding
    unverified_numbers: list[str]


def project(schema, payload):
    try:
        return schema.model_validate(payload).model_dump(mode="json")
    except ValidationError:
        raise HTTPException(502) from None
