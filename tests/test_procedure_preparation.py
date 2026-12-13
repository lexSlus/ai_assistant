import json
import uuid

import pytest
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
from test_chat_contract import ReplyModel

from goavisa.hierarchical_procedure import operation_planner
from goavisa.procedure_preparation import (
    preparation_context,
    preparation_schema,
    prepared_part_graph,
)


@pytest.mark.asyncio
async def test_resolved_operations_preserve_conditions_without_second_model_call():
    operations = [
        {"action": "Arrange", "subject": "travel", "question": "Arrange transport",
         "conditions": ["No vehicle available"], "completion_goal": "Return from the trip"},
        {"action": "Register", "subject": "training", "question": "Register for training",
         "conditions": ["Paid course", "Can I register myself?"],
         "completion_goal": "Attend training"},
    ]
    plan = await operation_planner(None).ainvoke({
        "requested_operations": operations, "requested_scope": "full_procedures",
        "shared_requirements": ["forms", "completion"],
        "requested_relation": "Is an order prescribed?",
    })
    assert [t.conditions for t in plan.tasks] == [op["conditions"] for op in operations]
    assert [t.question for t in plan.tasks] == [op["question"] for op in operations]
    assert plan.queries == ["Arrange travel", "Register training"]
    assert plan.relation_question == "Is an order prescribed?"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_path", [False, True])
async def test_prepare_reads_dependent_form_before_drafting_and_reuses_supplied_form(bad_path):
    sid, appendix, dependent = [str(uuid.uuid4()) for _ in range(3)]
    rows = [
        {"source_id": sid, "document_id": "policy", "source": "travel/policy.docx",
         "text": "Apply with form A.\nBefore travel attend briefing.\nAfter return file form B.",
         "sequence": 0, "total_chunks": 1},
        {"source_id": appendix, "document_id": "a", "source": "travel/form-A.docx",
         "text": "Applicant, date, signature, executor contact.", "sequence": 0, "total_chunks": 1},
    ]
    after = {"source_id": dependent, "document_id": "b", "source": "travel/form-B.docx",
             "text": "Return date and expenses.", "sequence": 0, "total_chunks": 1}
    prep = {"document_paths": ["training/form-A.docx" if bad_path else after["source"]]}
    calls = []

    async def read(value):
        assert value == {"document_paths": [after["source"]]}
        calls.append("read")
        return json.dumps([after])

    async def answer(value):
        calls.append("answer")
        assert value["sources"] == [*rows, after]
        assert value["task_contract"]["prepared_document_paths"] == [after["source"]]
        assert "source_outline" not in value["task_contract"]
        return {"draft": {"blocks": [{"text": "Complete lifecycle", "source_ids": [sid]}]}}

    paths = [r["source"] for r in [*rows, after]]
    schema = preparation_schema([after["source"]])
    with pytest.raises(ValidationError):
        schema.model_validate({"document_paths": ["training/form-A.docx"]})
    model = ReplyModel(profile={"structured_output": True}, responses=[
        AIMessage(content=json.dumps(prep)), AIMessage(content="Unexpected extra call"),
    ])
    graph = prepared_part_graph(model, RunnableLambda(read), RunnableLambda(answer))
    value = {"question": "Complete travel procedure", "sources": rows, "available_files": paths,
             "task_contract": {"scope": "full_procedures"}}
    if bad_path:
        with pytest.raises((ValidationError, StructuredOutputValidationError)):
            await graph.ainvoke(value)
        assert not calls
    else:
        await graph.ainvoke(value)
        assert calls == ["read", "answer"] and model.i == 1


@pytest.mark.asyncio
async def test_no_model_or_read_when_all_available_originals_are_complete():
    rows = [{"source": "procedure.docx", "source_id": "s0", "sequence": 0,
             "total_chunks": 1, "text": "Before entry: sign.\nAfter exit: return the pass."}]
    seen = []

    async def answer(state):
        seen.append(state["sources"])
        return {"draft": {"blocks": []}}

    await prepared_part_graph(None, None, RunnableLambda(answer)).ainvoke({
        "question": "Full procedure", "sources": rows, "available_files": ["procedure.docx"],
    })
    assert seen == [rows]


def test_selection_projection_preserves_distant_duties_and_does_not_hide_missing_pages():
    rows = [{"source": "policy.docx", "source_id": f"s{i}", "sequence": i,
             "total_chunks": 3, "text": text}
            for i, text in [(0, "Apply.\n\n"), (2, "After completion, record and sign.\n")]]
    docs, complete = preparation_context(list(reversed(rows)))
    assert not complete and not docs[0]["complete"]
    assert docs[0]["text"] == "\n\n".join(r["text"] for r in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("reader_complete", [True, False])
async def test_missing_parent_tail_is_loaded_before_any_model_or_answer(reader_complete):
    from goavisa.answer_review import AnswerReviewError

    pages = [{"source": "policy.docx", "source_id": f"s{i}", "sequence": i,
              "total_chunks": 2, "text": text} for i, text in enumerate([
                  "Submit application.", "If unavailable, procure; after delivery register.",
              ])]
    calls = []

    async def read(value):
        assert value == {"document_paths": ["policy.docx"]}
        calls.append("parent")
        return json.dumps(pages if reader_complete else pages[:1])

    async def answer(state):
        assert state["sources"] == pages
        assert state["incomplete_documents"] == []
        calls.append("answer")
        return {"draft": {"blocks": []}}

    # Unknown totals in an initial search hit must never prove that the parent is complete.
    hit = {k: v for k, v in pages[0].items() if k != "total_chunks"}
    graph = prepared_part_graph(None, RunnableLambda(read), RunnableLambda(answer))
    value = {"question": "Full procedure", "sources": [hit],
             "available_files": ["policy.docx"], "incomplete_documents": ["policy"]}
    if reader_complete:
        await graph.ainvoke(value)
        assert calls == ["parent", "answer"]
    else:
        with pytest.raises(AnswerReviewError, match="parent_document_incomplete"):
            await graph.ainvoke(value)
        assert calls == ["parent"]
