from __future__ import annotations

import re
import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

REFERENCE = re.compile(r"\[((?:file:)?[0-9a-fA-F-]{36})\]")
CITATION_GROUP = re.compile(
    r"\[((?:file:)?[0-9a-fA-F-]{36}(?:[\s,;]+(?:file:)?[0-9a-fA-F-]{36})*)\]"
)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)
    conversation_id: uuid.UUID | None = None
    request_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    client_turn_sequence: int = Field(default=1, ge=1)
    user_id: uuid.UUID | None = None

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("empty_query")
        return value.strip()


class DocumentChoice(BaseModel):
    choice_id: str
    label: str


class AgentReply(BaseModel):
    """The natural answer and references, not a proof of correctness or completeness."""

    answer: str = Field(
        description=(
            "Natural helpful answer in the user's language. "
            "Use [source_id] citations to the exact supporting excerpts for document facts. "
            "file: IDs only attach original files; they do not support factual claims."
        )
    )
    source_ids: list[
        Annotated[
            str,
            Field(pattern=r"^(file:)?[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$"),
        ]
    ] = Field(
        default_factory=list,
        description=(
            "Only exact excerpt/file IDs from initial retrieval or tools, cited in the answer. "
            "Empty for personal memory, chat history, and ordinary conversation."
        ),
    )
    document_choices: list[DocumentChoice] = Field(default_factory=list)
    status: Literal["resolved", "partial", "clarification"] = "resolved"


class CitedReply(AgentReply):
    """Cross-field checks run in the bounded review, after provider schema parsing."""

    @model_validator(mode="after")
    def citations_match(self):
        grouped_ids = {
            source
            for group in CITATION_GROUP.findall(self.answer)
            for source in re.split(r"[\s,;]+", group)
        }
        if set(REFERENCE.findall(self.answer)) != set(self.source_ids) or grouped_ids != set(
            self.source_ids
        ):
            raise ValueError(
                "source_ids must exactly match citations in answer. Use a separate "
                "[source_id] marker for each source, never [id1; id2]. Correct the full reply."
            )
        return self


class AnswerBlock(BaseModel):
    text: str = Field(
        description=(
            "A complete Markdown paragraph, list, draft, or table. No citation markers, IDs or "
            "reference numbers in this text: put evidence IDs in source_ids instead."
        )
    )
    source_ids: list[
        Annotated[
            str, Field(pattern=r"^(file:)?[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")
        ]
    ] = Field(
        default_factory=list,
        description=(
            "Exact evidence IDs supporting this block. Empty for conversation or invented draft "
            "wording; draft policy requirements still need evidence. file: IDs attach originals."
        ),
    )


class StructuredReply(BaseModel):
    """The model writes content; the API alone serializes citation punctuation."""

    blocks: list[AnswerBlock] = Field(min_length=1)
    follow_up: str | None = Field(
        default=None,
        description=(
            "Optional concrete next action offered AFTER completing this request, or null. "
            "Do not offer the action the user has already accepted; perform it in blocks. "
            "Do not put a second offer inside blocks."
        ),
    )
    document_choices: list[DocumentChoice] = Field(default_factory=list)
    status: Literal["resolved", "partial", "clarification"] = "resolved"


def plain_reply(value) -> AgentReply:
    """Adapt new structured blocks and existing checkpoints to the stable chat API."""
    if isinstance(value, dict) and "blocks" in value:
        value = StructuredReply.model_validate(value)
    if not isinstance(value, StructuredReply):
        return AgentReply.model_validate(value)
    paragraphs = []
    sources = []
    for block in value.blocks:
        refs = list(dict.fromkeys(block.source_ids))
        sources.extend(refs)
        # Legacy/native generations may redundantly put the same references in prose.
        # Normalize citation punctuation only; undeclared IDs remain visible to validation.
        text = CITATION_GROUP.sub(
            lambda match, refs=refs: (
                "" if set(re.split(r"[\s,;]+", match[1])) <= set(refs) else match[0]
            ),
            block.text,
        ).rstrip()
        paragraphs.append(
            text + ("\n\n" + " ".join(f"[{source}]" for source in refs) if refs else "")
        )
    if value.follow_up:
        paragraphs.append(value.follow_up)
    return AgentReply(
        answer="\n\n".join(paragraphs),
        source_ids=list(dict.fromkeys(sources)),
        document_choices=value.document_choices,
        status=value.status,
    )


class Citation(BaseModel):
    index: int
    text: str
    source: str
    file_url: str
    canonical_doc_id: str
    source_sha256: str
    locator_type: str
    locator_value: str
    excerpt_sha256: str


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    request_id: str
    client_turn_sequence: int
    status: str
    sources: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    document_choices: list[DocumentChoice] = Field(default_factory=list)
