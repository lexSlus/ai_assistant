import json
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from test_chat_contract import ReplyModel

from goavisa.answer_review import AnswerReviewError
from goavisa.compound_procedure import native_writer, reviewed_part_graph
from goavisa.document_reads import complete_document_tool
from goavisa.procedure_review import (
    ProcedureIssue,
    coverage_issues,
    procedure_evaluator,
    scoped_audit_schema,
    validate_corrections,
)
from goavisa.response_schema import PhaseAwareJudge
from goavisa.schemas import StructuredReply


@pytest.mark.asyncio
async def test_batched_reader_paginates_without_llm_and_reuses_request_originals():
    doc, other = str(uuid.uuid4()), str(uuid.uuid4())
    rows = [
        {
            "document_id": doc,
            "source_id": str(uuid.uuid4()),
            "source": "policy/form.docx",
            "sequence": i,
            "total_chunks": 14,
            "text": f"Field {i}",
        }
        for i in range(14)
    ]
    existing = {
        "document_id": other,
        "source_id": str(uuid.uuid4()),
        "source": "policy/main.docx",
        "sequence": 0,
        "total_chunks": 1,
        "text": "Submit the form and keep a record",
    }
    calls = []

    async def read(value):
        assert value["document_id"] == doc
        calls.append(value["start_sequence"])
        return rows[value["start_sequence"] : value["start_sequence"] + 6]

    reader = complete_document_tool(
        RunnableLambda(read),
        {
            "matches": [existing],
            "parent_reads": [{"document_id": other, "complete": True}],
            "catalog_window": [
                {"document_id": doc, "source": "policy/form.docx"},
                {"document_id": other, "source": "policy/main.docx"},
            ],
        },
    )
    payload = {"document_paths": ["policy/form.docx", "policy/main.docx"]}
    reply = {"blocks": [{"text": "All fields read", "source_ids": [r["source_id"] for r in rows]}]}
    model = ReplyModel(
        profile={"structured_output": True},
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "read_documents", "args": payload, "id": "read"}]
            ),
            AIMessage(content=json.dumps(reply)),
            AIMessage(content="Unexpected extra generation"),
        ],
    )
    result = await native_writer(
        model, StructuredReply, "Read complete originals", tools=[reader], model_call_limit=2
    ).ainvoke({"sources": []})
    assert result["read_sources"] == [*rows, existing]
    assert calls == [0, 6, 12] and model.i == 2
    assert json.loads(await reader.ainvoke(payload)) == [*rows, existing]
    assert calls == [0, 6, 12]
    with pytest.raises(ValueError, match="authorized catalog"):
        await reader.ainvoke({"document_paths": ["different-owner/form.docx"]})


@pytest.mark.asyncio
async def test_block_removal_keeps_original_indices_and_unmodified_accepted_blocks():
    sid = str(uuid.uuid4())
    blocks = [{"text": t, "source_ids": [sid]} for t in ["Other task", "Correct", "Wrong"]]

    async def writer(value):
        return {"blocks": blocks}

    async def patcher(value):
        return {
            "changes": [
                {"index": 0, "block": None},
                {"index": 2, "block": {"text": "Fixed", "source_ids": [sid]}},
                {"index": 3, "block": {"text": "Record", "source_ids": [sid]}},
            ]
        }

    async def judge(**kwargs):
        texts = [b["text"] for b in json.loads(kwargs["inputs"])["answer_blocks"]]
        return {"score": texts == ["Correct", "Fixed", "Record"], "comment": "Remove other task"}

    result = await reviewed_part_graph(
        RunnableLambda(writer), judge, RunnableLambda(patcher)
    ).ainvoke(
        {
            "question": "Assigned task",
            "original": "Assigned task",
            "attempts": 0,
            "history": [],
            "sources": [{"source_id": sid, "text": "Rule"}],
        }
    )
    assert result["review"]["score"]
    assert result["draft"]["blocks"][0] == blocks[1]
    assert result["changed_block_indices"] == []  # Invalidate cached window reviews after removal.
    assert blocks[0]["text"] == "Other task"


def test_judge_cannot_turn_template_attestation_or_invented_quote_into_requirement():
    source = {
        "document_id": "d",
        "source_id": "s",
        "text": "Applicant signs.\nTemplate author: Jones.",
    }
    audit = {
        "documents": [{"document_id": "d", "role": "applicable_form", "checked_points": "Fields"}],
        "issues": [
            {
                "action": "add_requirement",
                "basis": "template_attestation",
                "source_id": "s",
                "evidence_lines": [1],
            }
        ],
    }
    with pytest.raises(AnswerReviewError, match="unsupported_requirement"):
        validate_corrections(audit, [source])
    audit["issues"][0].update(basis="operative_rule", evidence_lines=[99])
    with pytest.raises(AnswerReviewError, match="unknown_evidence_line"):
        validate_corrections(audit, [source])
    audit["issues"][0].update(basis="applicant_field", evidence_lines=[0])
    validate_corrections(audit, [source])


def test_evidence_text_is_resolved_by_server_and_cannot_be_paraphrased_by_judge():
    source = {"document_id": "d", "source_id": "s", "text": "Applicant signs the form."}
    audit = {"documents": [{"document_id": "d"}], "issues": []}
    issue = ProcedureIssue(
        kind="completeness", action="add_requirement", basis="operative_rule",
        explanation="Signature required", source_id="s", evidence_lines=[0],
    )
    assert "evidence_quote" not in ProcedureIssue.model_json_schema()["properties"]
    audit["issues"] = [issue.model_dump()]
    validate_corrections(audit, [source])
    assert audit["issues"][0]["evidence_quote"] == source["text"]
    audit["issues"][0]["source_id"] = "invented"
    with pytest.raises(AnswerReviewError, match="unknown_evidence_line"):
        validate_corrections(audit, [source])


@pytest.mark.asyncio
async def test_native_review_schema_requires_each_original_excerpt():
    schema, slots = scoped_audit_schema(
        [
            {"document_id": "doc-a", "source_id": "excerpt-1",
             "source": "policy.docx", "text": "A"},
            {"document_id": "doc-a", "source_id": "excerpt-2",
             "source": "policy.docx", "text": "B"},
            {"document_id": "doc-b", "source_id": "excerpt-3", "source": "form.docx", "text": "C"},
        ]
    )
    assert slots == {
        "source_0": {"source_id": "excerpt-1"},
        "source_1": {"source_id": "excerpt-2"},
        "source_2": {"source_id": "excerpt-3"},
    }
    expected = {
        "coverage": {
            key: {"role": "background", "reason": "Heading", "requirements": []} for key in slots
        },
        "issues": [],
    }
    model = ReplyModel(
        profile={"structured_output": True},
        responses=[
            AIMessage(content=json.dumps(expected)),
            AIMessage(content="Unexpected extra call"),
        ],
    )
    result = (
        await PhaseAwareJudge(delegate=model)
        .with_structured_output(schema)
        .ainvoke(
            [HumanMessage(content="Check originals")],
        )
    )
    assert result.model_dump() == expected and model.i == 1


@pytest.mark.asyncio
async def test_empty_overall_issues_cannot_approve_a_missing_followup_requirement():
    sources = [
        {
            "document_id": "d",
            "source_id": "s",
            "source": "travel.docx",
            "text": "Submit the request.\nAfter return, file the expense report.",
        }
    ]
    audit = {
        "coverage": {
            "source_0": {
                "role": "operative_rules",
                "reason": "Application and completion duties",
                "requirements": [
                    {
                        "evidence_lines": [1],
                        "basis": "operative_rule",
                        "answer_block": None,
                        "answer_lines": [],
                        "missing_detail": "The follow-up report is missing.",
                    }
                ],
            }
        },
        "issues": [],
    }
    model = ReplyModel(
        profile={"structured_output": True},
        responses=[
            AIMessage(content=json.dumps(audit)),
            AIMessage(content="Unexpected extra generation"),
        ],
    )
    result = await procedure_evaluator(PhaseAwareJudge(delegate=model))(
        inputs=json.dumps(
            {
                "resolved_task": {
                    "task": "Travel",
                    "task_contract": {"scope": "full_procedures", "requirements": []},
                },
                "answer_blocks": [{"text": "Submit a request.", "source_ids": ["s"]}],
            }
        ),
        outputs="Submit a request.",
        context=json.dumps({"sources": sources}),
    )
    assert not result["score"] and "follow-up report" in result["comment"]
    assert model.i == 1


def test_coverage_requires_actual_answer_text_and_correct_citation_but_allows_source_overlap():
    sources = [
        {"document_id": "d", "source_id": "s1", "source": "policy", "text": "Heading only."},
        {"document_id": "d", "source_id": "s2", "source": "policy", "text": "Submit the report."},
        {
            "document_id": "d",
            "source_id": "s3",
            "source": "policy",
            "text": "Submit the report. Keep a copy.",
        },
    ]
    _, slots = scoped_audit_schema(sources)
    match = {
        "evidence_lines": [0],
        "basis": "operative_rule",
        "answer_block": 0,
        "answer_lines": [0],
        "missing_detail": "",
    }
    coverage = {
        key: {"role": "background", "reason": "No further requirements", "requirements": []}
        for key in slots
    }
    coverage["source_1"] = {
        "role": "operative_rules",
        "reason": "Required action",
        "requirements": [match],
    }
    blocks = [{"text": "Submit the report.", "source_ids": ["s1"]}]
    assert coverage_issues(coverage, slots, sources, blocks)[0]["kind"] == "grounding"
    blocks[0]["source_ids"] = ["s3"]
    assert not coverage_issues(coverage, slots, sources, blocks)
    match["answer_lines"] = [1]
    with pytest.raises(AnswerReviewError, match="unknown_answer_line"):
        coverage_issues(coverage, slots, sources, blocks)
