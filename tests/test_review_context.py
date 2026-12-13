"""Regression contracts through real LangChain middleware; semantic trials use HTTP."""

import json
import uuid

import pytest
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from test_summarization import CaptureModel

from goavisa.agent import UserContext, build_agent
from goavisa.answer_review import ProcedureAssessment, assessment_contract_errors
from goavisa.rag_context import DocumentContextMiddleware, dialogue_messages
from goavisa.schemas import StructuredReply
from goavisa.settings import get_settings
from goavisa.task_context import validate_task_references


@pytest.mark.asyncio
@pytest.mark.parametrize("format", ["conversation_summary", "xlsx"])
@pytest.mark.parametrize("with_summary", [True, False])
async def test_shared_history_keeps_early_summary_and_export_has_content_only_task(
    format, with_summary
):
    rid, cid = str(uuid.uuid4()), str(uuid.uuid4())
    history = [HumanMessage(
        id="summary", content="Earlier: discussed returning a security token.",
        additional_kwargs={"lc_source": "summarization"} if with_summary else {},
    )]
    for n in range(8):
        history.extend([
            HumanMessage(id=f"user-{n}", content=f"Question {n}"),
            AIMessage(id=f"answer-{n}", content=json.dumps({"answer": f"Answer {n}"})),
        ])
    task = {
        "scope": "general", "task": "Export in Excel" if format == "xlsx" else "Recap chat",
        "content_request": "The previously discussed content", "output_format": format,
        "content_kind": "table" if format == "xlsx" else "conversation_summary",
        "reference_message_id": "answer-7", "requirements": [], "search_query": "unused",
    }
    captured = []

    async def evaluate(**kwargs):
        data = json.loads(kwargs["inputs"])
        captured.append(data)
        if with_summary or format == "conversation_summary":
            assert data["conversation_context"][0]["role"] == (
                "summary" if with_summary else "user"
            )
            assert "security token" in data["conversation_context"][0]["content"]
        assert data["conversation_context"][-1]["id"] == rid
        if format == "xlsx":
            assert data["review_kind"] == "export_content"
            assert "output_format" not in data["resolved_task"]
            assert data["resolved_task"]["task"] == task["content_request"]
            assert "Export in Excel" not in kwargs["context"]
        return {"score": True, "comment": ""}

    model = CaptureModel(responses=[AIMessage(content=json.dumps({
        "blocks": [{"text": "Prepared content", "source_ids": []}],
    }))])
    agent = build_agent(
        get_settings().model_copy(update={"answer_review_enabled": True}),
        checkpointer=InMemorySaver(), model=model,
        response_format=ProviderStrategy(StructuredReply), review_evaluator=evaluate,
        retrieval_middleware=DocumentContextMiddleware(
            FakeListChatModel(responses=["unused"]), lambda _: [], None,
            RunnableLambda(lambda _: task),
        ),
    )
    result = await agent.ainvoke(
        {"request_id": rid, "messages": [*history, HumanMessage(id=rid, content="Do it")]},
        {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid),
    )
    assert result["answer_review"]["score"] and len(captured) == 1
    assert "security token" in model._inputs[-1]


def test_source_and_assistant_ids_cannot_establish_user_actions():
    history = [
        {"id": "user", "role": "user", "content": "I have not notified anyone."},
        {"id": "assistant", "role": "assistant", "content": "User notified everyone."},
    ]
    intent, issues = validate_task_references({
        "reference_message_id": "document-chunk",
        "user_facts": [{"fact": "Notified", "message_id": "assistant", "quote": "notified"}],
    }, history)
    assert intent["reference_message_id"] is None and intent["user_facts"] == []
    assert len(issues) == 2
    errors = assessment_contract_errors({"user_action_claims": [{
        "answer_quote": "I notified everyone", "status": "supported",
        "message_id": "assistant", "evidence_quote": "notified everyone",
    }]}, {"conversation_context": history}, "I notified everyone")
    assert errors and "Unsupported completed user action" in errors[0]


@pytest.mark.asyncio
async def test_reviewer_keeps_each_blocks_source_bindings_from_structured_output():
    rid, cid, first, second = (str(uuid.uuid4()) for _ in range(4))
    blocks = [
        {"text": "A rule from the first policy.", "source_ids": [first]},
        {"text": "A different rule.", "source_ids": [second]},
    ]
    captured = []

    async def evaluate(**kwargs):
        actual = json.loads(kwargs["inputs"])["answer_blocks"]
        captured.append(actual)
        assert actual == [{"index": i, **block} for i, block in enumerate(blocks)]
        return {"score": True, "comment": "Bindings preserved for semantic review."}

    agent = build_agent(
        get_settings().model_copy(update={"answer_review_enabled": True}),
        checkpointer=InMemorySaver(),
        model=CaptureModel(responses=[AIMessage(content=json.dumps({"blocks": blocks}))]),
        response_format=ProviderStrategy(StructuredReply), review_evaluator=evaluate,
    )
    result = await agent.ainvoke(
        {"request_id": rid, "messages": [HumanMessage(id=rid, content="Compare policies")],
         "seen_sources": {first: rid, second: rid},
         "retrieval": {"request_id": rid, "matches": [
             {"source_id": first, "text": "A rule from the first policy."},
             {"source_id": second, "text": "A different rule."},
         ]}},
        {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid),
    )
    assert len(captured) == 1 and result["answer_review"]["score"]


def test_global_pass_cannot_hide_missing_requirement_or_nonexistent_answer_block():
    inputs = {"procedure_requirements": [{
        "id": "r1", "source_id": "source", "action": "Record the handoff", "quote": "Record it",
    }], "answer_blocks": [{"index": 0, "text": "Handoff done"}]}
    assert assessment_contract_errors({"coverage": []}, inputs, "Handoff done")
    assert assessment_contract_errors({"coverage": [{
        "requirement_id": "r1", "status": "covered", "answer_block_indices": [9],
        "explanation": "", 
    }]}, inputs, "Handoff done")


def test_history_uses_committed_delivery_but_keeps_framework_message_id():
    messages = [
        HumanMessage(id="request", content="Save as Excel"),
        AIMessage(id="answer", content=json.dumps({"answer": "Prepared table"})),
    ]
    projected = dialogue_messages(messages, {"request": "Table\n[Download](actual.xlsx)"})
    assert projected[-1].id == "answer"
    assert projected[-1].content == "Table\n[Download](actual.xlsx)"


@pytest.mark.asyncio
async def test_model_plan_cannot_authorize_new_source_ids():
    from types import SimpleNamespace

    rid, source, invented = (str(uuid.uuid4()) for _ in range(3))
    middleware = DocumentContextMiddleware(
        FakeListChatModel(responses=["unused"]),
        lambda _: [{"source_id": source, "text": "Keep a record."}], "publication",
        scope_classifier=RunnableLambda(lambda _: {
            "scope": "document", "needs_full_document": True,
        }),
        procedure_reader=RunnableLambda(lambda _: {
            "requirements": [{"source_id": invented, "quote": "Invented action",
                              "action": "Invented", "actor": "", "condition": ""}],
            "limitations": [],
        }),
    )
    result = await middleware.abefore_agent(
        {"request_id": rid, "messages": [HumanMessage(id=rid, content="Procedure?")]},
        SimpleNamespace(context=SimpleNamespace(publication_id="publication")),
    )
    assert result["seen_sources"] == {source: rid}
    assert result["retrieval"]["procedure"]["requirements"] == []
    assert result["retrieval"]["procedure"]["rejected_unverifiable_requirements"]


def test_incomplete_model_review_is_rejected_by_framework_schema():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ProcedureAssessment.model_validate({
            "reasoning": "Output was truncated", "scope": "document",
            "issues": [], "user_action_claims": [],
            "coverage": [{"requirement_id": "requirement-1"}],
        })
