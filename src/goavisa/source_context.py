"""Lossless source projection for model context; persisted tool receipts stay intact."""

import json
from contextlib import suppress

from langchain_core.messages import ToolMessage

from goavisa.evidence import SOURCE_TOOLS, tool_payload

TEXT_KEYS = {
    "source_id", "document_id", "source", "text", "headings", "sequence",
    "total_chunks", "effective_status",
}


def compact_sources(rows):
    return [{key: value for key, value in row.items() if key in TEXT_KEYS} for row in rows]


def factor_source_metadata(rows):
    """Store identical document metadata once; retain every excerpt and its exact text.

    This is a model-input projection only. Document indices are local to this payload;
    citation IDs, receipts and persisted graph state remain unchanged.
    """
    if not rows or not all(isinstance(r, dict) and r.get("document_id") for r in rows):
        return {"sources": rows}
    groups = {}
    for row in rows:
        groups.setdefault(row["document_id"], []).append(row)
    documents, positions = [], {}
    for doc, members in groups.items():
        common = {
            key: value for key, value in members[0].items()
            if key in TEXT_KEYS - {"source_id", "text", "sequence"}
            and all(key in row and row[key] == value for row in members)
        }
        positions[doc] = len(documents)
        documents.append(common)
    return {
        "documents": documents,
        "sources": [
            {"document_index": positions[row["document_id"]],
             **{key: value for key, value in row.items()
                if key not in documents[positions[row["document_id"]]]}}
            for row in rows
        ],
    }


def project_source_payload(value):
    """Factor source arrays in a model input; never mutate persisted evidence.

    Only transport result strings are decoded. Source text is always retained exactly.
    Headings already present verbatim in the text use offsets into that same text.
    """
    if isinstance(value, list):
        if value and all(isinstance(row, dict) and row.get("source_id")
                         and row.get("document_id") for row in value):
            rows = []
            for original in value:
                row = dict(original)
                text = row.get("text")
                if isinstance(text, str) and isinstance(row.get("headings"), list):
                    row["headings"] = [
                        {"text_span": [text.index(h), text.index(h) + len(h)]}
                        if isinstance(h, str) and h and h in text else h
                        for h in row["headings"]
                    ]
                rows.append(row)
            return factor_source_metadata(rows)
        return [project_source_payload(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, child in value.items():
        if key == "result" and isinstance(child, str):
            with suppress(ValueError):
                child = json.loads(child)
        result[key] = child if key == "text" else project_source_payload(child)
    return result


def project_source_messages(messages, initial_sources, *, include_human=True):
    """Lossless metadata factoring AFTER within-call text deduplication."""
    projected = []
    for message in project_tool_messages(messages, initial_sources):
        eligible = (include_human and message.type == "human") or (
            isinstance(message, ToolMessage) and message.name in SOURCE_TOOLS
        )
        if eligible and isinstance(message.content, str):
            with suppress(ValueError):
                data = json.loads(message.content)
                data = project_source_payload(data)
                message = message.model_copy(update={
                    "content": json.dumps(data, ensure_ascii=False),
                })
        projected.append(message)
    return projected


def source_body(row):
    """Compare an immutable excerpt across search context and exact-reader formats.

    Search context prepends the source path; the reader returns the original text.
    Only that exact metadata prefix is ignored, never whitespace or document wording.
    Returned evidence keeps its original bytes; this key is used only for comparison.
    """
    text, source = row.get("text"), row.get("source")
    if isinstance(text, str) and isinstance(source, str) and source:
        return text.removeprefix(source + "\n")
    return text


def deduplicate_evidence(value, known=None):
    """Reference identical bodies for the same immutable source ID within one call.

    Numeric tool results and changed text under the same ID are retained. A reference
    points to text already present in this model call, never to a past invisible call.
    """
    known = {} if known is None else known
    if isinstance(value, list):
        return [deduplicate_evidence(item, known) for item in value]
    if not isinstance(value, dict):
        return value
    result = dict(value)
    if value.get("tool") in SOURCE_TOOLS and isinstance(value.get("result"), str):
        with suppress(ValueError):
            result["result"] = json.loads(value["result"])
    sid, text = value.get("source_id"), value.get("text")
    if isinstance(sid, str) and isinstance(text, str):
        body = source_body(value)
        if known.get(sid) == body:
            result.pop("text")
            result["text_reference"] = sid
        elif sid in known:
            # Conflicting content is never replaced by an ambiguous reference, including
            # a later repetition of either version. Keep the evidence for inspection.
            known[sid] = None
        else:
            known[sid] = body
    return {key: deduplicate_evidence(item, known) for key, item in result.items()}


def project_tool_messages(messages, initial_sources):
    known = {}
    for row in initial_sources:
        sid = row.get("source_id")
        if sid and row.get("text"):
            body = source_body(row)
            known[sid] = body if sid not in known or known[sid] == body else None
    projected = []
    for message in messages:
        if (isinstance(message, ToolMessage) and message.name in SOURCE_TOOLS
                and message.status != "error"):
            data = tool_payload(message)
            if data is not None:
                data = deduplicate_evidence(data, known)
                if (message.name == "search_documents" and isinstance(data, dict)
                        and isinstance(data.get("matches"), list)):
                    # Report information gain from model-visible evidence, not merely
                    # the number of returned hits. Search remains available for new gaps.
                    matches = data["matches"]
                    data["retrieval_progress"] = {
                        "new_excerpts": sum("text" in row for row in matches),
                        "reused_excerpts": sum("text_reference" in row for row in matches),
                    }
                message = message.model_copy(update={
                    "content": json.dumps(data, ensure_ascii=False),
                })
        projected.append(message)
    return projected


def search_without_progress(messages, request_id):
    """Pause repeated no-gain searches; successful exact reading resets the pause."""
    start = next((i for i, m in enumerate(messages) if m.id == request_id), len(messages))
    repeated = 0
    for message in messages[start:]:
        if not isinstance(message, ToolMessage) or message.name not in SOURCE_TOOLS:
            continue
        if message.status == "error":
            continue
        if message.name != "search_documents":
            repeated = 0
            continue
        try:
            data = json.loads(message.content)
        except (ValueError, TypeError):
            repeated = 0
            continue
        progress = data.get("retrieval_progress", {}) if isinstance(data, dict) else {}
        repeated = repeated + 1 if progress.get("new_excerpts") == 0 else 0
    return repeated >= 2
