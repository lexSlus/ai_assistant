"""Bounded execution/provenance tests; actual answer quality is checked via HTTP."""

import json
import uuid
from collections import Counter

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from test_chat_contract import ReplyModel

from goavisa.agent import UserContext, build_agent
from goavisa.answer_review import (
    AnswerReviewError,
    SourceAssessment,
    answer_evaluator,
    source_audit_errors,
)
from goavisa.compound_procedure import (
    CompoundProcedureMiddleware,
    native_writer,
    procedure_graph,
    reviewed_part_graph,
)
from goavisa.response_schema import PhaseAwareJudge
from goavisa.schemas import StructuredReply, plain_reply
from goavisa.settings import get_settings
from goavisa.source_context import deduplicate_evidence, project_tool_messages


def test_projection_preserves_changed_text_and_numeric_tool_results_without_mutating_receipts():
    initial = [{"source_id": "a", "text": "Original condition AND exception"}]
    payload = [*initial, {"source_id": "a", "text": "A different view"},
               {"source_id": "a", "value": 45, "row": 6},
               {"source_id": "b", "text": "Independent condition"}]
    receipt = ToolMessage(content=json.dumps(payload), tool_call_id="read1", name="read_document")
    original = receipt.model_dump()
    projected = project_tool_messages([receipt], initial)
    result = json.loads(projected[0].content)
    assert result[0] == {"source_id": "a", "text_reference": "a"}
    assert result[1:] == payload[1:]
    assert receipt.model_dump() == original
    assert projected[0].tool_call_id == receipt.tool_call_id
    reviewed = deduplicate_evidence([
        {"tool": "initial_retrieval", "result": initial},
        {"tool": "read_document", "result": json.dumps(payload)},
    ])
    assert reviewed[1]["result"][0]["text_reference"] == "a"
    assert reviewed[1]["result"][1:] == payload[1:]


def test_source_audit_cannot_silently_skip_an_original_or_use_a_fabricated_quote():
    sources = [{"source_id": "a", "text": "Submit AND record."},
               {"source_id": "b", "text": "Reference heading"}]
    audit = {"source_audit": [{"source_index": 0, "not_applicable_reason": "", "clauses": [{
        "evidence_quote": "Submit AND record.", "answer_block_indices": [0],
        "missing_detail": "Recording step omitted",
    }]}]}
    inputs = {"answer_blocks": [{"text": "Submit"}]}
    assert 'exactly once' in source_audit_errors(audit, sources, inputs)[0]
    audit['source_audit'].append({
        'source_index': 1, 'not_applicable_reason': 'Heading', 'clauses': [],
    })
    assert 'Recording step omitted' in source_audit_errors(audit, sources, inputs)[0]
    audit['source_audit'][0]['clauses'][0]['evidence_quote'] = 'Nonexistent deadline'
    assert 'Unverifiable' in source_audit_errors(audit, sources, inputs)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [False, True])
async def test_only_failed_part_rewritten_forms_read_once_main_agent_skipped(rejected):
    rid, cid, pub, main, form = [str(uuid.uuid4()) for _ in range(5)]
    ids = [str(uuid.uuid4()) for _ in range(3)]
    main_source = {"source_id": ids[0], "document_id": main, "sequence": 0,
                   "source": "Policies/main.docx", "total_chunks": 1,
                   "text": "Travel and training require separate forms."}
    extra_sources = [{"source_id": ids[i + 1], "document_id": form, "sequence": i,
                      "total_chunks": 2, "text": f"Required approval {i}."} for i in range(2)]
    calls, reads = Counter(), []
    retrieval = {
        "request_id": rid, "publication_id": pub, "original_query": "Travel and training",
        "intent": {"scope": "document", "needs_full_document": True,
                   "content_kind": "instruction", "output_format": "answer"},
        "query_results": [{"query": "Travel"}, {"query": "Training"}],
        "matches": [main_source], "parent_reads": [{"document_id": main, "complete": True}],
        "catalog_window": [{"document_id": main, "source": "Policies/main.docx"},
                           {"document_id": form, "source": "Policies/form.docx"}],
    }

    async def allocate(value):
        calls["allocate"] += 1
        return {"parts": [{"title": q, "query_indices": [i],
                           "document_paths": ["Policies/main.docx", "Policies/form.docx"]}
                          for i, q in enumerate(["Travel", "Training"])],
                "connection_question": ""}

    async def read(value):
        reads.append(value)
        assert value["document_id"] == form
        return [extra_sources[value["start_sequence"]]]

    async def write(value):
        q = "Travel" if "family: Travel." in value["part_question"] else "Training"
        assert value["part_question"].endswith("Travel and training")
        calls[q] += 1
        assert len(value["sources"]) == 3
        return {"blocks": [{"text": f"{q} attempt {calls[q]}", "source_ids": ids}],
                "status": "resolved", "follow_up": None}

    async def evaluate(**kwargs):
        task = json.loads(kwargs["inputs"])["resolved_task"]["task"]
        q = "Travel" if "family: Travel." in task else "Training"
        calls[f"review_{q}"] += 1
        passed = q == "Training" or (calls[q] == 2 and not rejected)
        return {"score": passed, "comment": "" if passed else "A required approval is omitted."}

    class Retrieval(AgentMiddleware):
        async def abefore_agent(self, state, runtime):
            return {"retrieval": retrieval, "seen_sources": {ids[0]: rid}}

    async def forbidden_global_review(**kwargs):
        raise AssertionError("Already reviewed immutable blocks must not trigger a global rewrite")

    part = reviewed_part_graph(RunnableLambda(write), evaluate)
    async def final_answer(value):
        assert {row["source_id"] for row in value["sources"]} == set(ids)
        return {"draft": {"blocks": [{"text": "Travel attempt 2; Training attempt 1",
                                        "source_ids": ids}]},
                "review": {"score": True, "comment": ""}}

    graph = procedure_graph(RunnableLambda(allocate), RunnableLambda(read), part,
                            RunnableLambda(final_answer))
    agent = build_agent(
        get_settings(), checkpointer=InMemorySaver(), model=ReplyModel(responses=[]),
        review_evaluator=forbidden_global_review, retrieval_middleware=Retrieval(),
        compound_workflow=CompoundProcedureMiddleware(graph),
    )
    payload = {"request_id": rid, "messages": [HumanMessage(content="Travel and training", id=rid)]}
    config = {"configurable": {"thread_id": cid}}
    if rejected:
        with pytest.raises(AnswerReviewError, match="compound_part_review_rejected"):
            await agent.ainvoke(payload, config, context=UserContext("owner", cid, pub))
    else:
        result = await agent.ainvoke(payload, config, context=UserContext("owner", cid, pub))
        reply = plain_reply(result["structured_response"])
        assert "Travel attempt 2" in reply.answer and "Training attempt 1" in reply.answer
        assert result["answer_review"]["score"]
        assert result["compound_procedure"]["completed"]
        assert set(reply.source_ids) == set(ids)
        assert all(result["seen_sources"][sid] == rid for sid in ids)
        saved = await agent.aget_state(config)
        assert saved.values["compound_procedure"]["request_id"] == rid and not saved.next
    assert calls == {"allocate": 1, "Travel": 2, "Training": 1,
                     "review_Travel": 2, "review_Training": 1}
    assert len(reads) == 2  # Two pages of one form, even though both branches use it.


@pytest.mark.asyncio
async def test_unretrieved_source_cannot_pass_branch_review():
    source, invented = str(uuid.uuid4()), str(uuid.uuid4())

    async def write(value):
        return {"blocks": [{"text": "Claim", "source_ids": [invented]}]}

    async def judge(**kwargs):
        raise AssertionError("Do not pay a judge to validate an unknown ID")

    graph = reviewed_part_graph(RunnableLambda(write), judge)
    result = await graph.ainvoke({
        "question": "Procedure", "original": "Procedure", "attempts": 0, "history": [],
        "sources": [{"source_id": source, "text": "Original"}],
    })
    assert result["attempts"] == 2 and not result["review"]["score"]


@pytest.mark.asyncio
async def test_focused_writer_uses_native_final_phase_without_another_generation():
    sid = str(uuid.uuid4())
    expected = {"blocks": [{"text": "Read source", "source_ids": [sid]}],
                "follow_up": None, "document_choices": [], "status": "resolved"}
    message = AIMessage(content=[
        {"type": "text", "text": "Preparing the answer", "phase": "commentary"},
        {"type": "text", "text": json.dumps(expected), "phase": "final_answer"},
    ])
    model = ReplyModel(responses=[message, AIMessage(content="Unexpected extra generation")],
                       profile={"structured_output": True})
    writer = native_writer(model, StructuredReply, "Use supplied evidence")
    actual = await writer.ainvoke({"part_question": "Procedure", "admitted": [sid]})
    assert actual == expected and model.i == 1


@pytest.mark.asyncio
async def test_focused_agent_reads_missing_form_and_reviewer_receives_actual_text():
    sid, doc = str(uuid.uuid4()), str(uuid.uuid4())
    row = {"source_id": sid, "document_id": doc, "source": "Policy/form.docx",
           "text": "The applicant signs and records the date.", "sequence": 0, "total_chunks": 1}

    @tool
    async def read_document(document_id: str, start_sequence: int = 0) -> str:
        """Read an authorized original document by full path."""
        assert document_id == "Policy/form.docx" and start_sequence == 0
        return json.dumps([row])

    reply = {"blocks": [{"text": row["text"], "source_ids": [sid]}], "status": "resolved"}
    model = ReplyModel(profile={"structured_output": True}, responses=[
        AIMessage(content="", tool_calls=[{"name": "read_document", "id": "read_form",
                                           "args": {"document_id": "Policy/form.docx"}}]),
        AIMessage(content=json.dumps(reply)), AIMessage(content="Unexpected call"),
    ])

    async def judge(**kwargs):
        assert json.loads(kwargs["context"])["sources"] == [row]
        return {"score": True, "comment": ""}

    graph = reviewed_part_graph(
        native_writer(model, StructuredReply, "Read the form", tools=[read_document]), judge,
    )
    result = await graph.ainvoke({"question": "Procedure", "original": "Procedure",
                                 "sources": [], "attempts": 0, "history": []})
    assert result["review"]["score"] and result["sources"] == [row]
    assert model.i == 2 and result["attempts"] == 1


@pytest.mark.asyncio
async def test_final_repair_changes_only_failed_block_without_research_or_whole_generation():
    sid = str(uuid.uuid4())
    original = {"blocks": [{"text": "Incomplete", "source_ids": [sid]},
                            {"text": "Already correct", "source_ids": [sid]}]}
    calls = Counter()

    async def write(value):
        calls['write'] += 1
        return original

    async def patch(value):
        calls['patch'] += 1
        assert value['previous_draft'] == original
        return {"changes": [{"index": 0, "block": {
            "text": "Action AND required record", "source_ids": [sid],
        }}]}

    async def judge(**kwargs):
        calls['review'] += 1
        return {"score": calls['review'] == 2, "comment": "Missing subsequent record"}

    graph = reviewed_part_graph(RunnableLambda(write), judge, RunnableLambda(patch))
    result = await graph.ainvoke({
        "question": "Entire procedure", "original": "Entire procedure", "attempts": 0,
        "history": [], "sources": [{"source_id": sid, "text": "Action AND required record"}],
    })
    assert calls == {'write': 1, 'patch': 1, 'review': 2}
    assert result['draft']['blocks'][1] == original['blocks'][1]
    assert original['blocks'][0]['text'] == 'Incomplete'
    assert result['draft']['blocks'][0]['text'] == 'Action AND required record'


@pytest.mark.asyncio
async def test_judge_parses_final_phase_and_preserves_native_assessment():
    expected = {'source_audit': [], 'reasoning': 'No issues', 'scope': 'document',
                'issues': [], 'user_action_claims': []}
    model = ReplyModel(profile={'structured_output': True}, responses=[AIMessage(content=[
        {'type': 'text', 'phase': 'commentary', 'text': 'I will inspect the sources'},
        {'type': 'text', 'phase': 'final_answer', 'text': json.dumps(expected)},
    ]), AIMessage(content='Unexpected retry')])
    result = await PhaseAwareJudge(delegate=model).with_structured_output(SourceAssessment).ainvoke(
        [HumanMessage(content='Inspect original evidence')],
    )
    assert result.model_dump() == expected and model.i == 1


@pytest.mark.asyncio
async def test_source_windows_reuse_only_unchanged_accepted_work_and_invalidate_on_new_evidence(
    monkeypatch,
):
    calls = []
    sources = [{'source_id': str(uuid.uuid4()), 'text': f'Rule {i}'} for i in range(16)]

    def factory(**options):
        async def judge(**kwargs):
            context = json.loads(kwargs['context'])
            data = json.loads(kwargs['inputs'])
            calls.append([row['source_id'] for row in context['sources']])
            audits = []
            for i, row in enumerate(context['sources']):
                block = 0 if row['source_id'] == sources[0]['source_id'] else 1
                missing = block == 0 and data['answer_blocks'][0]['text'] != 'Corrected'
                audits.append({'source_index': i, 'not_applicable_reason': '',
                               'answer_block_indices': [block], 'clauses': [{
                    'evidence_quote': row['text'], 'answer_block_indices': [block],
                    'missing_detail': 'Missing condition' if missing else '',
                }] if missing else []})
            return {'source_audit': audits, 'scope': 'document', 'reasoning': 'Checked',
                    'issues': [], 'user_action_claims': []}
        return judge

    monkeypatch.setattr('goavisa.answer_review.create_async_llm_as_judge', factory)
    evaluator = answer_evaluator(ReplyModel(responses=[]), exhaustive_sources=True)
    data = {'resolved_task': {'task': 'Procedure'}, 'answer_blocks': [
        {'text': 'Incomplete', 'source_ids': [sources[0]['source_id']]},
        {'text': 'Other correct block', 'source_ids': [sources[8]['source_id']]},
    ]}
    args = {
        'inputs': json.dumps(data), 'outputs': json.dumps({'answer': 'Draft', 'source_ids': []}),
        'context': json.dumps({'sources': sources}),
    }
    first = await evaluator(**args)
    assert not first['score'] and len(calls) == 2
    data['answer_blocks'][0]['text'] = 'Corrected'
    args['inputs'] = json.dumps(data)
    second = await evaluator(**args, previous_review=first, changed_block_indices=[0])
    assert second['score'] and len(calls) == 3
    assert second['checks']['source_windows'][1]['reused_after_block_patch']
    sources[8]['text'] = 'A revised rule with an extra prerequisite'
    args['context'] = json.dumps({'sources': sources})
    third = await evaluator(**args, previous_review=second, changed_block_indices=[0])
    assert third['score'] and len(calls) == 5
