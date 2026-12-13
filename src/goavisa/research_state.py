"""Request-scoped reading coverage, derived from original evidence, without an LLM call."""

import json
from collections import defaultdict
from copy import deepcopy

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from goavisa.document_reads import document_coverage
from goavisa.evidence import SOURCE_TOOLS, source_records
from goavisa.model_outcomes import value_hash


class DocumentSelection(BaseModel):
    operation_index: int = Field(ge=0)
    document_id: str
    source_id: str


def bind_research_documents(state, selections):
    initial = deepcopy(state.get("retrieval", {}))
    if initial.get("request_id") != state.get("request_id"):
        raise ValueError("No current research to update")
    contract = initial.get("research_scope", {})
    operations = contract.get("operations", [])
    if not operations:
        raise ValueError("No requested procedural operation to bind")
    rows = list(source_records(initial.get("matches", [])))
    messages = state.get("messages", [])
    start = next((i for i, m in enumerate(messages) if m.id == state["request_id"]), len(messages))
    for message in messages[start:]:
        if (message.type == "tool" and message.name in SOURCE_TOOLS
                and getattr(message, "status", None) != "error"):
            rows.extend(source_records(message))
    by_id = {r["source_id"]: r for r in rows}
    grouped = defaultdict(list)
    for selection in selections:
        s = DocumentSelection.model_validate(selection)
        row = by_id.get(s.source_id)
        if (s.operation_index >= len(operations) or row is None
                or row.get("document_id") != s.document_id):
            raise ValueError(
                "Document selection must cite a source ID in that document read this turn"
            )
        grouped[s.operation_index].append(s)
    for index, bindings in grouped.items():
        operations[index] = {**operations[index], "selection": "evidence_binding",
                             "primary_document_ids": list(dict.fromkeys(
                                 s.document_id for s in bindings)),
                             "selection_evidence": [{"source_id": s.source_id} for s in bindings]}
    initial["research_scope"] = {**contract, "operations": operations,
                                  "primary_document_ids": list(dict.fromkeys(
                                      d for op in operations for d in op["primary_document_ids"]))}
    return initial


@tool
def select_research_documents(selections: list[DocumentSelection], runtime: ToolRuntime) -> Command:
    """Confirm or correct governing documents for an unresolved procedural operation.

    Use its zero-based operation index from research_scope and document/source IDs already
    read this turn. The server resolves the original evidence. Select the user's action,
    not another process mentioning the same resource. For each changed operation include
    all its necessary primary documents. Reading coverage is checked separately.
    """
    try:
        if not 1 <= len(selections) <= 8:
            raise ValueError("Provide between one and eight evidence bindings")
        initial = bind_research_documents(runtime.state, selections)
    except ValueError as error:
        return Command(update={"messages": [ToolMessage(
            content=str(error), tool_call_id=runtime.tool_call_id,
            name="select_research_documents", status="error",
        )]})
    return Command(update={"retrieval": initial, "messages": [ToolMessage(
        content=json.dumps(initial["research_scope"], ensure_ascii=False),
        tool_call_id=runtime.tool_call_id, name="select_research_documents",
    )]})


def reading_state(state):
    """Coverage uses actual sequence coordinates, never a model's 'complete' flag."""
    rid, initial = state.get("request_id"), state.get("retrieval", {})
    if initial.get("request_id") != rid:
        return {"request_id": rid, "primary_readiness": "missing_current_retrieval"}
    catalog = {r["document_id"]: r for r in initial.get("catalog_window", [])}
    collected = list(source_records(initial.get("matches", [])))
    seen = {r["source_id"] for r in collected}
    messages = state.get("messages", [])
    start = next((i for i, m in enumerate(messages) if m.id == rid), len(messages))
    receipts = []
    for message in messages[start:]:
        if message.type != "tool" or message.name not in SOURCE_TOOLS:
            continue
        if getattr(message, "status", None) == "error":
            continue
        rows = list(source_records(message))
        ids = {r["source_id"] for r in rows}
        receipts.append({"tool_call_id": message.tool_call_id, "tool": message.name,
                         "new_source_count": len(ids - seen), "source_count": len(ids)})
        seen.update(ids)
        collected.extend(rows)
    groups = defaultdict(list)
    for row in collected:
        if row.get("document_id"):
            groups[row["document_id"]].append(row)
    documents = []
    for doc, rows in groups.items():
        documents.append(document_coverage(
            rows, doc, total_chunks=catalog.get(doc, {}).get("chunks"),
        ))
    contract = initial.get("research_scope") or {}
    primary = set(contract.get("primary_document_ids", []))
    procedure = bool(initial.get("intent", {}).get("needs_full_document"))
    complete_ids = {d["document_id"] for d in documents if d["complete"]}
    gaps = [{"kind": "unread_primary", "document_id": doc}
            for doc in sorted(primary - complete_ids)]
    if procedure and not primary:
        gaps.append({"kind": "primary_not_selected"})
    for operation in contract.get("operations", []):
        if not operation.get("primary_document_ids") or operation.get("selection") == "discovery":
            gaps.append({"kind": "primary_not_confirmed", "request": operation.get("request")})
    return {"version": 2, "request_id": rid,
            "publication_id": initial.get("publication_id"),
            "task_hash": value_hash(initial.get("intent", {})),
            "primary_document_ids": sorted(primary), "documents": documents,
            "primary_readiness": ("incomplete" if gaps else "complete" if procedure
                                  else "not_required"),
            "gaps": gaps, "tool_receipts": receipts,
            "coverage_limit": ("Reading coverage only. Required references and semantic "
                               "completeness must still be checked against original clauses.")}


def restrict_document_reader(tools, research, catalog):
    """Exclude complete documents from the next call's schema, not from stored tools."""
    complete = {d["document_id"] for d in research.get("documents", []) if d["complete"]}
    if not complete or not catalog:
        return tools
    known = {r["document_id"] for r in catalog}
    known.update(d["document_id"] for d in research.get("documents", []))
    unread = sorted(known - complete)
    # Stay within the provider's enum limits. Exact readers/search remain available.
    if len(unread) > 200:
        return tools
    projected = []
    for available_tool in tools:
        name = (available_tool.get("name") if isinstance(available_tool, dict)
                else getattr(available_tool, "name", None))
        if name != "read_document":
            projected.append(available_tool)
            continue
        if not unread:
            continue
        definition = deepcopy(convert_to_openai_tool(available_tool))
        definition["function"]["parameters"]["properties"]["document_id"]["enum"] = unread
        definition["function"]["description"] += (
            " Documents already completely present in this request are excluded. "
            "Use their existing original text; read another document only for a specific gap."
        )
        projected.append(definition)
    return projected


class ResearchStateMiddleware(AgentMiddleware):
    async def abefore_model(self, state, runtime):
        return {"research": reading_state(state)}


def research_binding(state):
    return value_hash({"scope": state.get("retrieval", {}).get("research_scope"),
                       "reading": reading_state(state)})


def require_primary_readiness(state, reply):
    """A resolved procedure cannot bypass unperformed primary reading or unresolved scope."""
    from goavisa.procedures import require_prepared_procedure

    require_prepared_procedure(state, reply)
    if not state.get("research"):
        return
    current = reading_state(state)
    if (reply.status == "resolved" and current["primary_readiness"] not in
            {"complete", "not_required"}):
        from goavisa.answer_review import AnswerReviewError

        raise AnswerReviewError("primary_research_incomplete")
