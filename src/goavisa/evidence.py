"""Record source IDs in standard graph state; this is provenance, not semantic grading."""

import json

from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langgraph.types import Command

SOURCE_TOOLS = {
    "search_documents",
    "catalog_documents",
    "read_document",
    "read_documents",
    "read_sources",
    "read_context",
    "read_sections",
    "inspect_tables",
    "read_table_rows",
    "read_table_cell",
    "rank_table_row",
    "rank_table_column",
}


class SourceToolResultError(RuntimeError):
    """A document service returned an unreadable result, not usable source evidence."""


def tool_payload(message):
    """Original tool data, independent of model projections; support old checkpoints."""
    artifact = getattr(message, "artifact", None)
    if isinstance(artifact, dict) and artifact.get("goavisa_source_result_version") == 1:
        return artifact["payload"]
    try:
        return json.loads(message.content) if isinstance(message.content, str) else message.content
    except ValueError as error:
        raise SourceToolResultError("invalid_source_tool_result") from error


def source_records(value, *, require_text=True):
    """Traverse source records, decoding transport strings but never document text."""
    if isinstance(value, ToolMessage):
        if value.status == "error":
            return
        value = tool_payload(value)
    elif isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return
    if isinstance(value, dict):
        if (isinstance(value.get("source_id"), str)
                and (not require_text or isinstance(value.get("text"), str))):
            yield value
        for key, child in value.items():
            if key != "text" and (isinstance(child, (list, dict)) or key == "result"):
                yield from source_records(child, require_text=require_text)
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (dict, list)):
                yield from source_records(child, require_text=require_text)


def source_ids(value):
    yield from (row["source_id"] for row in source_records(value, require_text=False))


@wrap_tool_call
async def record_sources(request, handler):
    result = await handler(request)
    if (
        request.tool_call["name"] not in SOURCE_TOOLS
        or not isinstance(result, ToolMessage)
        or result.status == "error"
    ):
        return result
    content = tool_payload(result)
    artifact = {"goavisa_source_result_version": 1, "payload": content}
    if result.artifact is not None:
        artifact["upstream"] = result.artifact
    result = result.model_copy(update={"artifact": artifact})
    admitted = {source: request.state["request_id"] for source in source_ids(content)}
    return Command(update={"messages": [result], "seen_sources": admitted})
