import asyncio
import json

import pytest
from pydantic import ValidationError

from goavisa.answer_review import AnswerReviewError
from goavisa.procedure_assessment import assessment_schema, procedure_assessor

ROWS = [{"source_id": "s1", "document_id": "d1", "source": "travel/policy.docx",
         "text": "Submit application.\nAfter returning register expenses."}]
BLOCKS = [{"index": 0, "text": "Submit application.", "source_ids": ["s1"]}]


def accepted():
    return {"aspects": {key: {"finding": "Applicable rules are conveyed."} for key in (
        "request_scope", "procedure_completion", "forms_and_responsibilities",
        "conditions_and_order")}, "blocks": {"block_0": {"finding": "Cited original supports it."}}}


def omitted():
    return {"kind": "completeness", "action": "add_requirement", "basis": "operative_rule",
            "source_id": "s1", "evidence_lines": [1],
            "explanation": "Record expenses after return.",
            "applies_because": "The requested full trip procedure includes return duties."}


def payload():
    return {"inputs": json.dumps({"resolved_task": {"task": "Travel procedure",
                                                    "content_request": "Travel procedure"},
                                   "answer_blocks": BLOCKS}),
            "outputs": json.dumps({"answer": "Submit application.", "source_ids": ["s1"]}),
            "context": json.dumps({"sources": ROWS})}


def test_assessment_requires_every_aspect_and_block_and_inline_defect_details():
    schema = assessment_schema(ROWS, BLOCKS)
    for part, key in [("aspects", "procedure_completion"), ("blocks", "block_0")]:
        data = accepted()
        del data[part][key]
        with pytest.raises(ValidationError):
            schema.model_validate(data)
    for invalid in [{"issues": []}, {"finding": ""},
                    {"finding": "Accepted", "issues": [omitted()]},
                    {"issues": [{**omitted(), "source_id": "fake"}]}]:
        data = accepted()
        data["aspects"]["procedure_completion"] = invalid
        with pytest.raises(ValidationError):
            schema.model_validate(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_line", [False, True])
async def test_omission_has_original_evidence_without_duplicate_answer(monkeypatch, bad_line):
    def make_judge(**options):
        async def judge(**value):
            assert "Submit application." not in value["outputs"]
            inputs = json.loads(value["inputs"])
            assert "content_request" not in inputs["resolved_task"]
            context = json.loads(value["context"])
            assert not context["audit_slots"]  # no hundreds of per-line decisions
            data = accepted()
            issue = omitted()
            if bad_line:
                issue["evidence_lines"] = [90]
            data["aspects"]["procedure_completion"] = {"issues": [issue]}
            return data
        return judge

    monkeypatch.setattr("goavisa.procedure_assessment.create_async_llm_as_judge", make_judge)
    assess = procedure_assessor(None)
    if bad_line:
        with pytest.raises(AnswerReviewError, match="unknown_evidence_line"):
            await assess(**payload())
    else:
        result = await assess(**payload())
        assert not result["score"]
        assert "After returning register expenses." in result["comment"]


@pytest.mark.asyncio
async def test_technical_failure_does_not_start_queued_assessments(monkeypatch):
    started = []
    gate = asyncio.Event()

    def make_judge(**options):
        async def judge(**value):
            started.append(len(started))
            if len(started) == 1:
                await gate.wait()
                raise RuntimeError("Provider failed")
            if len(started) == 3:
                gate.set()
            await asyncio.sleep(0.02)
            return accepted()
        return judge

    monkeypatch.setattr("goavisa.procedure_assessment.create_async_llm_as_judge", make_judge)
    assess = procedure_assessor(None)
    results = await asyncio.gather(*(assess(**payload()) for _ in range(6)), return_exceptions=True)
    assert len(started) == 3
    assert sum(isinstance(r, AnswerReviewError) for r in results) == 3
