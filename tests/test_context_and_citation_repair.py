"""Protect current evidence and substantive rejection while reducing repeat work."""

import json
import uuid

import pytest
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_summarization import CaptureModel

from goavisa.agent import UserContext, build_agent
from goavisa.answer_review import answer_evaluator
from goavisa.citation_repairs import validated_citation_repairs, validated_quote_repairs
from goavisa.rag_context import dialogue_messages, project_delivered_history
from goavisa.schemas import StructuredReply
from goavisa.settings import get_settings
from goavisa.source_context import project_tool_messages, search_without_progress


def test_history_preserves_user_corrections_and_latest_reply_but_not_rejected_drafts():
    source = str(uuid.uuid4())
    old = {"source_id": source, "text": "Current policy text"}
    accepted = {"blocks": [{"text": "Accepted", "source_ids": [source]}]}
    messages = [
        HumanMessage(content="Earlier summary", id="summary",
                     additional_kwargs={"lc_source": "summarization"}),
        HumanMessage(content="Do not say I already submitted it", id="old"),
        AIMessage(content="", tool_calls=[{"id": "old-read", "name": "read_sources",
                                          "args": {"source_ids": [source]}}]),
        ToolMessage(content=json.dumps([old]), name="read_sources", tool_call_id="old-read"),
        AIMessage(content=json.dumps({"blocks": [{"text": "I submitted it"}]})),
        AIMessage(content=json.dumps(accepted), id="accepted"),
        HumanMessage(content="What happens next?", id="now"),
        AIMessage(content="", tool_calls=[{"id": "new-read", "name": "read_sources",
                                          "args": {"source_ids": [source]}}]),
        ToolMessage(content=json.dumps([old]), name="read_sources", tool_call_id="new-read"),
    ]
    before = [m.model_dump() for m in messages]
    projected = project_tool_messages(project_delivered_history(messages, "now"), [])
    text = "\n".join(str(m.content) for m in projected)
    assert "Do not say I already submitted it" in text and "Earlier summary" in text
    assert '"I submitted it"' not in text and "Accepted" in text
    assert [m.tool_call_id for m in projected if m.type == "tool"] == ["new-read"]
    # Clearing history precedes deduplication: the active source body cannot be dangling.
    assert json.loads(projected[-1].content)[0]["text"] == old["text"]
    assert [m.model_dump() for m in messages] == before


def test_no_gain_search_pauses_only_current_turn_and_reading_resets_it():
    def receipt(new):
        return ToolMessage(name="search_documents", tool_call_id=str(uuid.uuid4()),
                           content=json.dumps({"retrieval_progress": {"new_excerpts": new}}))
    messages = [HumanMessage(id="old", content="Old"), receipt(0), receipt(0),
                HumanMessage(id="now", content="New")]
    assert not search_without_progress(messages, "now")
    messages.extend([receipt(0), receipt(0)])
    assert search_without_progress(messages, "now")
    messages.append(ToolMessage(name="read_document", tool_call_id="read", content="[]"))
    assert not search_without_progress(messages, "now")
    messages.extend([receipt(0), receipt(1)])
    assert not search_without_progress(messages, "now")


def patch_fixture():
    source = str(uuid.uuid4())
    return ({
        "reasoning": "Text correct, replace unrelated citation", "scope": "document",
        "issues": [{"kind": "citation", "explanation": "Cite assignment", "source_id": source,
                    "evidence_quote": "Administration is assigned to IT."}],
        "user_action_claims": [],
        "citation_repairs": [{"issue_index": 0, "block_index": 0, "source_ids": [source],
                              "support": [{"source_id": source, "evidence_quote":
                                           "Administration is assigned to IT."}]}],
    }, {"answer_blocks": [{"index": 0, "text": "IT administers the system", "source_ids": []}]},
        [{"source_id": source, "text": "Administration is assigned to IT."}])


@pytest.mark.parametrize("defect", ["grounding", "quote", "id", "block", "duplicate"])
def test_citation_repair_cannot_hide_material_error_or_invent_evidence(defect):
    assessment, inputs, evidence = patch_fixture()
    if defect == "grounding":
        assessment["issues"][0]["kind"] = "grounding"
    elif defect == "quote":
        assessment["citation_repairs"][0]["support"][0]["evidence_quote"] = "User submitted it"
    elif defect == "id":
        assessment["citation_repairs"][0]["source_ids"] = [str(uuid.uuid4())]
    elif defect == "block":
        assessment["citation_repairs"][0]["block_index"] = 5
    else:
        assessment["citation_repairs"] *= 2
    _, errors = validated_citation_repairs(assessment, inputs, evidence)
    assert errors


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["citation", "precision"])
async def test_same_judge_call_repairs_without_writer_or_review_rerun(monkeypatch, kind):
    assessment, inputs, evidence = patch_fixture()
    source = evidence[0]["source_id"]
    unrelated = str(uuid.uuid4())
    rid, cid = str(uuid.uuid4()), str(uuid.uuid4())
    calls = []
    if kind == "precision":
        inputs["answer_blocks"][0]["text"] = "Record the details in the form."
        evidence[0]["text"] = "Form fields: name and address."
        assessment["issues"][0]["kind"] = "precision"
        assessment["citation_repairs"] = []
        assessment["quote_repairs"] = [{"issue_index": 0, "block_index": 0,
                                        "original_text": "the details", "source_id": source,
                                        "replacement_quote": "name and address"}]

    def make_judge(**_):
        async def judge(**kwargs):
            calls.append(kwargs)
            return assessment
        return judge

    monkeypatch.setattr("goavisa.answer_review.create_async_llm_as_judge", make_judge)
    evaluator = answer_evaluator(None)
    original = {"blocks": [{"text": inputs["answer_blocks"][0]["text"],
                             "source_ids": [unrelated if kind == "citation" else source]}]}
    model = CaptureModel(responses=[AIMessage(content=json.dumps(original))])
    agent = build_agent(
        get_settings().model_copy(update={"answer_review_enabled": True}),
        checkpointer=InMemorySaver(), model=model,
        response_format=ProviderStrategy(StructuredReply),
        review_evaluator=evaluator,
    )
    result = await agent.ainvoke({
        "request_id": rid, "messages": [HumanMessage(content="Who administers it?", id=rid)],
        "seen_sources": {source: rid, unrelated: rid},
        "retrieval": {"request_id": rid, "intent": {"scope": "document"},
                      "matches": [*evidence, {"source_id": unrelated, "text": "Another rule."}]},
    }, {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid))
    assert len(model._inputs) == len(calls) == 1
    assert result["answer_review"]["score"] and result["answer_review"]["attempts"] == 1
    expected = (original["blocks"][0]["text"] if kind == "citation" else
                "Record «name and address» in the form.")
    assert result["structured_response"].blocks[0].text == expected
    assert result["structured_response"].blocks[0].source_ids == [source]
    projected = dialogue_messages(result["messages"])
    assert projected[-1].additional_kwargs["historical_source_ids"] == [source]
    assert unrelated not in projected[-1].content


@pytest.mark.parametrize("defect", [
    "invented_quote", "whole_block", "ambiguous_span", "actor", "number",
])
def test_quote_repair_rejects_unverifiable_or_nonlocal_change(defect):
    assessment, inputs, evidence = patch_fixture()
    assessment["issues"][0]["kind"] = "precision"
    inputs["answer_blocks"][0]["text"] = "Record the details in the form."
    evidence[0]["text"] = "Form fields: name and address."
    patch = {"issue_index": 0, "block_index": 0, "original_text": "the details",
             "source_id": evidence[0]["source_id"], "replacement_quote": "name and address"}
    if defect == "invented_quote":
        patch["replacement_quote"] = "An invented requirement"
    elif defect == "whole_block":
        patch["original_text"] = inputs["answer_blocks"][0]["text"]
    elif defect == "ambiguous_span":
        inputs["answer_blocks"][0]["text"] += " Repeat the details."
    elif defect == "actor":
        assessment["issues"][0]["kind"] = "grounding"
    else:
        inputs["answer_blocks"][0]["text"] = "The limit is 5 units."
        patch["original_text"] = "5"
        patch["replacement_quote"] = evidence[0]["text"] = "6"
    assessment["quote_repairs"] = [patch]
    accepted, errors = validated_quote_repairs(assessment, inputs, evidence, [])
    assert not accepted and errors


@pytest.mark.asyncio
async def test_valid_citation_edit_does_not_approve_other_material_issue(monkeypatch):
    assessment, inputs, evidence = patch_fixture()
    assessment["issues"].append({"kind": "completeness", "explanation": "Missing required step",
                                  "source_id": None, "evidence_quote": ""})
    def make_judge(**_):
        async def judge(**kwargs):
            return assessment
        return judge
    monkeypatch.setattr("goavisa.answer_review.create_async_llm_as_judge", make_judge)
    result = await answer_evaluator(None)(inputs=json.dumps(inputs),
                                         context=json.dumps(evidence),
                                         outputs=json.dumps({"answer": "Incomplete answer"}))
    assert not result["score"] and not result["citation_repairs"]
