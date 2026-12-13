"""Validate narrow source-backed edits after semantic review; no free-text rewriting."""

import re

from pydantic import BaseModel, Field

from goavisa.evidence import source_records
from goavisa.task_context import contains_quote


class CitationSupport(BaseModel):
    source_id: str
    evidence_quote: str


class CitationRepair(BaseModel):
    issue_index: int = Field(ge=0)
    block_index: int = Field(ge=0)
    # A complete replacement set: the judge must check ALL claims of this block.
    source_ids: list[str] = Field(min_length=1)
    support: list[CitationSupport] = Field(min_length=1)


class QuoteRepair(BaseModel):
    issue_index: int = Field(ge=0)
    block_index: int = Field(ge=0)
    original_text: str = Field(min_length=1)
    source_id: str
    replacement_quote: str = Field(min_length=1)


def evidence_texts(value):
    """Only actual source records, never quotes authored by the judge or the draft."""
    yield from ((row["source_id"], row["text"]) for row in source_records(value))


def validated_citation_repairs(assessment, inputs, context):
    """Literal provenance gates after semantic review; invalid edits remain failures."""
    issues = assessment.get("issues", [])
    blocks = inputs.get("answer_blocks", [])
    texts = {}
    for sid, text in evidence_texts(context):
        texts.setdefault(sid, []).append(text)
    accepted, errors, used_issues, used_blocks = [], [], set(), set()
    for raw in assessment.get("citation_repairs", []):
        repair = CitationRepair.model_validate(raw).model_dump()
        issue, block = repair["issue_index"], repair["block_index"]
        ids = repair["source_ids"]
        quotes = repair["support"]
        valid = (
            issue < len(issues) and issues[issue]["kind"] == "citation"
            and block < len(blocks) and issue not in used_issues and block not in used_blocks
            and len(ids) == len(set(ids))
            and all(not sid.startswith("file:") and sid in texts for sid in ids)
            and set(ids) == {quote["source_id"] for quote in quotes}
            and all(any(contains_quote(text, quote["evidence_quote"])
                        for text in texts.get(quote["source_id"], [])) for quote in quotes)
        )
        if not valid:
            errors.append("Invalid citation-only repair; keep the defect unresolved.")
            continue
        used_issues.add(issue)
        used_blocks.add(block)
        accepted.append(repair)
    return accepted, errors


def validated_quote_repairs(assessment, inputs, context, citation_repairs):
    """Allow a local vague phrase to become an exact source quotation, not free rewriting."""
    issues, blocks = assessment.get("issues", []), inputs.get("answer_blocks", [])
    texts = {}
    for sid, text in evidence_texts(context):
        texts.setdefault(sid, []).append(text)
    used_issues = {p["issue_index"] for p in citation_repairs}
    used_blocks = {p["block_index"] for p in citation_repairs}
    accepted, errors = [], []
    for raw in assessment.get("quote_repairs", []):
        patch = QuoteRepair.model_validate(raw).model_dump()
        issue, block = patch["issue_index"], patch["block_index"]
        original, sid = patch["original_text"], patch["source_id"]
        valid = (
            issue < len(issues) and issues[issue]["kind"] == "precision"
            and block < len(blocks) and issue not in used_issues and block not in used_blocks
            and not sid.startswith("file:")
            and any(contains_quote(text, patch["replacement_quote"]) for text in texts.get(sid, []))
            and blocks[block]["text"].count(original) == 1
            and original != blocks[block]["text"]
            and not re.search(r"\d", original + patch["replacement_quote"])
        )
        if not valid:
            errors.append("Invalid local quotation repair; keep the defect unresolved.")
            continue
        accepted.append(patch)
        used_issues.add(issue)
        used_blocks.add(block)
    return accepted, errors


CITATION_REPAIR_INSTRUCTIONS = """
Small defects must not cause unnecessary full rewrites. Ignore optional wording, formatting
and stylistic preferences. An explicit limitation already present anywhere in the answer
satisfies that limitation; do not demand a second statement or an unavailable user manual.
Do not relax substantive checks: wrong actors, conditions, numbers, invented requirements,
missing applicable steps or needed unread forms remain grounding/completeness issues.
For EACH question the user asked, locate a direct answer or an explicit source limitation
in this draft; an offer to answer it next does not count. Administrative maintenance duties
are not the same relation as a system's purpose/daily use by the requesting user. When an
actionable how-to involves submitting a specified form, a department/channel alone is not
enough: require the referenced form, its addressee, signer and concrete fields when available.
If that form is listed in available_files but not read, report incomplete research. Do not
apply this procedural completeness rule to a definition, quantity lookup or narrow follow-up.

Use kind=citation ONLY when the block's ENTIRE unchanged factual text is supported by the
supplied evidence and the sole defect is its source_ids. In the SAME assessment, supply a
citation_repairs entry with the zero-based issue_index and block_index, the COMPLETE corrected
source_ids for that block and short exact supporting quotations for EVERY resulting source ID.
Verify every claim of the unchanged block against that resulting set before proposing it.
Do not propose citation-only repair for unsupported, misleading or incomplete prose. Never
invent an ID or use catalog/file metadata as factual support. A semantic wording change needs
an ordinary material issue and a writer correction. Use citation_repairs=[] if none apply.
The application validates these links/quotes and changes source_ids only, never block text.

One other narrow repair is supported: kind=precision for an existing vague phrase that can
be made concrete by replacing that phrase with a short EXACT quotation already present in
the evidence (for example a source form's exact fields). Supply quote_repairs with issue_index,
block_index, original_text copied exactly once from that block, source_id, replacement_quote.
The application replaces only that span with «replacement_quote» and appends its source ID.
Assess the ENTIRE resulting block in the SAME review: preserve its meaning, conditions and
grammar. This cannot add a missing procedural step, remove a false assertion, rewrite a whole
block, change a number or actor, or skip unread evidence. Those need a writer correction.
Do not flag style as precision. Use quote_repairs=[] unless the exact quotation fully resolves
the defect without other changes. Each repaired block/issue can have only one repair.
"""
