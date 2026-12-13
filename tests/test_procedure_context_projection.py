"""Model-visible projection: preserve evidence while removing redundant serialization."""

import copy
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from goavisa.answer_review import AnswerReviewError
from goavisa.compound_procedure import reviewed_part_graph
from goavisa.procedure_review import audit_payload, coverage_issues, scoped_audit_schema
from goavisa.source_context import factor_source_metadata, project_source_messages


def restore(payload):
    if "documents" not in payload:
        return payload["sources"]
    return [{**payload["documents"][r["document_index"]],
             **{k: v for k, v in r.items() if k != "document_index"}}
            for r in payload["sources"]]


def test_metadata_roundtrip_preserves_mixed_missing_fields_and_source_order():
    rows = [
        {"document_id": "d", "source_id": "a", "source": "policy", "text": "Before work.",
         "headings": ["Duties"], "total_chunks": 2, "sequence": 0},
        {"document_id": "f", "source_id": "c", "source": "form", "text": "Signature."},
        {"document_id": "d", "source_id": "b", "source": "policy", "text": "After work.",
         "headings": ["Records"], "sequence": 1},
    ]
    before = copy.deepcopy(rows)
    assert restore(factor_source_metadata(rows)) == rows == before
    # Missing metadata is not invented from another chunk of the same document.
    assert "total_chunks" not in factor_source_metadata(rows)["documents"][0]


def test_tool_projection_references_only_identical_visible_text_and_preserves_receipt():
    first = {"document_id": "d", "source_id": "s", "source": "policy", "text": "Before work."}
    changed = {**first, "text": "Before work AND after instruction."}
    tool = ToolMessage(content=json.dumps([first, changed]), tool_call_id="read",
                       name="read_documents")
    messages = [HumanMessage(content=json.dumps({"sources": [first]})), tool]
    before = [m.model_dump() for m in messages]
    projected = project_source_messages(messages, [first])
    initial = restore(json.loads(projected[0].content))
    read = restore(json.loads(projected[1].content))
    assert initial == [first]
    assert read == [
        {k: v for k, v in first.items() if k != "text"} | {"text_reference": "s"}, changed,
    ]
    assert [m.model_dump() for m in messages] == before
    # A fresh model call must receive its own original text, not an invisible reference.
    assert restore(json.loads(project_source_messages([tool], [])[0].content))[0] == first


def test_judge_gets_one_answer_with_all_exact_sources_and_changed_task_constraints():
    sources = [{"document_id": "d", "source_id": "s", "source": "policy", "text": "Keep records."}]
    blocks = [{"index": 0, "text": "Keep records.", "source_ids": ["s"]}]
    inputs = {"resolved_task": {"task": "Procedure", "content_request": "Procedure"},
              "answer_blocks": blocks}
    _, slots = scoped_audit_schema(sources)
    packed = audit_payload(json.dumps(inputs), json.dumps({"answer": "Keep records.",
                           "source_ids": ["s"], "status": "resolved"}), {"sources": sources}, slots)
    projected_blocks = json.loads(packed["inputs"])["answer_blocks"]
    assert projected_blocks == [{"index": 0, "lines": {"0": "Keep records."}, "source_ids": ["s"]}]
    assert json.loads(packed["inputs"])["resolved_task"] == {"task": "Procedure"}
    assert json.loads(packed["outputs"]) == {"status": "resolved"}
    restored = restore(json.loads(packed["context"]))
    for row in restored:
        row["text"] = "\n".join(row.pop("lines").values())
    assert restored == sources
    inputs["resolved_task"]["content_request"] = "Only the conditional case"
    projected = audit_payload(json.dumps(inputs), "{}", {"sources": sources}, slots)
    assert "conditional" in projected["inputs"]


def test_compact_audit_cannot_mark_absent_answer_as_covered():
    source = {"source_id": "s", "document_id": "d", "source": "policy", "text": "Before work."}
    _, slots = scoped_audit_schema([source])
    coverage = {"source_0": {"role": "operative_rules", "reason": "Prerequisite", "requirements": [{
        "evidence_lines": [0], "basis": "operative_rule", "answer_block": None,
        "answer_lines": [], "missing_detail": "",
    }]}}
    with pytest.raises(AnswerReviewError, match="coverage_without_answer"):
        coverage_issues(coverage, slots, [source], [])


@pytest.mark.asyncio
async def test_distinct_original_constraint_is_kept_for_legacy_assembly():
    async def write(value):
        assert value["part_question"] == "Travel"
        assert value["original_question"] == "Travel only if permitted"
        assert "connection_question" not in value
        return {"blocks": [{"text": "Conditional", "source_ids": []}]}

    await reviewed_part_graph(RunnableLambda(write), None).ainvoke({
        "question": "Travel", "original": "Travel only if permitted", "sources": [],
        "attempts": 0, "history": [],
    })
