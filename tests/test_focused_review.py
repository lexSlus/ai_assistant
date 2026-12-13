import asyncio
import json

import pytest

from goavisa.answer_review import AnswerReviewError
from goavisa.focused_review import (
    COMPLETENESS_PROMPT,
    build_jobs,
    checked_assessment,
    completeness_schema,
    focused_evaluator,
    original_sources,
)


def test_prompt_placeholders_can_be_rendered_by_openevals():
    assert '<task>{}</task>' in COMPLETENESS_PROMPT.format(inputs='{}', context='{}', outputs='[]')


def payload():
    return {
        "inputs": json.dumps({"expected_scope": "document", "resolved_task": {"task": "How?"},
                              "answer_blocks": [
                                  {"index": 0, "text": "Team A installs it.", "source_ids": ["a"]},
                                  {"index": 1, "text": "Use the form.", "source_ids": ["b"]}]}),
        "context": json.dumps([{"tool": "read_document", "result": {"sources": [
            {"source_id": "a", "text": "An administrator installs it."},
            {"source_id": "b", "text": "Team A administers it.\nUse the form.\n"
             "Record the handover."},
        ]}}]), "outputs": "{}",
    }


def pass_check(job):
    if job["kind"] == "grounding":
        return {"defects": [], "condition_checks": []}
    _, slots = completeness_schema(job["sources"], job["blocks"])
    return {"coverage": {key: {'applicability_reason': 'Applicable test procedure',
                              'requirements': [{'source_lines': [int(n)], 'aspect': 'action',
                                                'covered_by': [0],
                                                'missing_lines': []} for n in value['lines']],
                              'unread_references': []} for key, value in slots.items()}}


@pytest.mark.asyncio
async def test_exact_citations_and_missing_original_line_both_block_delivery():
    async def judge(job):
        result = pass_check(job)
        if job["kind"] == "grounding" and job["blocks"][0]["index"] == 0:
            assert [s["source_id"] for s in job["sources"]] == ["a"]
            assert "Team A administers" not in json.dumps(job["sources"])
            result["defects"] = [{"block_index": 0, "start_line": 0, "end_line": 0,
                                  "explanation": "Organisational actor is not established."}]
        if job["kind"] == "completeness":
            assert len(job["sources"]) == 2
            result["coverage"]["source_1"]["requirements"][-1].update(
                covered_by=[], missing_lines=[2])
        return result
    result = await focused_evaluator(judge_call=judge)(**payload())
    assert not result["score"]
    issues = result["checks"]["grounding"]["assessment"]["issues"]
    assert {i["kind"] for i in issues} == {"citation", "completeness"}
    assert issues[-1]["evidence_quote"] == "Record the handover."


@pytest.mark.asyncio
async def test_framework_cache_rechecks_changed_block_and_whole_coverage():
    calls = []
    async def judge(job):
        calls.append(job)
        return pass_check(job)
    evaluate, value = focused_evaluator(judge_call=judge), payload()
    assert (await evaluate(**value))["score"]
    assert len(calls) == 3
    assert (await evaluate(**value))["score"]
    assert len(calls) == 3
    inputs = json.loads(value["inputs"])
    inputs["answer_blocks"][0]["text"] = "The administrator installs it."
    value["inputs"] = json.dumps(inputs)
    await evaluate(**value)
    assert len(calls) == 5
    assert {job["kind"] for job in calls[3:]} == {"grounding", "completeness"}
    inputs["resolved_task"]["task"] = "Different task"
    value["inputs"] = json.dumps(inputs)
    await evaluate(**value)
    assert len(calls) == 8


def test_citation_change_and_new_evidence_invalidate_relevant_jobs():
    value = payload()
    inputs, evidence = json.loads(value["inputs"]), json.loads(value["context"])
    jobs = build_jobs(inputs, evidence)
    inputs["answer_blocks"][0]["source_ids"].append("b")
    changed = build_jobs(inputs, evidence)
    assert jobs[0]["sources"] != changed[0]["sources"]
    assert len(changed[0]["sources"]) == 2
    assert jobs[-1] == changed[-1]  # Coverage does not grade citations a second time.


def test_reference_read_in_another_window_does_not_trigger_another_read():
    value = payload()
    jobs = build_jobs(json.loads(value['inputs']), json.loads(value['context']))
    job = jobs[-1]
    job['read_sources'] = [{'document_id': 'already-read'}]
    result = pass_check(job)
    result['coverage']['source_0']['unread_references'] = [{
        'evidence_quote': 'An administrator installs it.', 'target_document_id': 'already-read',
        'explanation': 'A reviewer incorrectly claims another window was unread.',
    }]
    assert checked_assessment(job, result)['score']
    result['coverage']['source_0']['unread_references'][0]['evidence_quote'] = 'Invented reference'
    with pytest.raises(AnswerReviewError, match='not_in_source'):
        checked_assessment(job, result)


def test_no_silent_source_conflicts_or_unread_citations():
    with pytest.raises(AnswerReviewError, match="conflicting"):
        original_sources([{"source_id": "a", "text": "first"},
                          {"source_id": "a", "text": "different"}])
    value = payload()
    inputs = json.loads(value["inputs"])
    inputs["answer_blocks"][0]["source_ids"] = ["unread"]
    with pytest.raises(AnswerReviewError, match="unavailable"):
        build_jobs(inputs, json.loads(value["context"]))


def test_incomplete_coverage_and_fabricated_span_cannot_pass():
    value = payload()
    jobs = build_jobs(json.loads(value["inputs"]), json.loads(value["context"]))
    with pytest.raises(AnswerReviewError, match="span"):
        checked_assessment(jobs[0], {"condition_checks": [], "defects": [{"block_index": 0,
            "start_line": 0, "end_line": 20, "explanation": "bad"}]})
    result = pass_check(jobs[-1])
    result["coverage"].pop("source_1")
    with pytest.raises(ValueError):
        checked_assessment(jobs[-1], result)


def test_missing_requirement_feedback_is_derived_from_its_original_slot():
    value = payload()
    job = build_jobs(json.loads(value['inputs']), json.loads(value['context']))[-1]
    result = pass_check(job)
    match = result['coverage']['source_1']['requirements'][-1]
    match.update(covered_by=[], missing_lines=[2])
    issue = checked_assessment(job, result)['issues'][0]
    assert issue['source_id'] == 'b'
    assert issue['evidence_quote'] == 'Record the handover.'
    assert issue['explanation'].endswith(issue['evidence_quote'])
    match['missing_lines'] = [0]  # Existing line, but outside this requirement.
    with pytest.raises(AnswerReviewError, match='coordinates'):
        checked_assessment(job, result)


def test_one_covered_aspect_cannot_override_missing_condition_on_the_same_source_line():
    value = payload()
    job = build_jobs(json.loads(value['inputs']), json.loads(value['context']))[-1]
    result = pass_check(job)
    result['coverage']['source_1']['requirements'].append({
        'source_lines': [1], 'aspect': 'condition', 'covered_by': [], 'missing_lines': [1],
    })
    check = checked_assessment(job, result)
    assert not check['score']
    assert check['issues'][0]['evidence_quote'] == 'Use the form.'


def test_condition_mismatch_blocks_even_when_general_grounding_finds_no_defects():
    job = {'kind': 'grounding', 'blocks': [{'index': 0,
            'text': 'If your group has no stock, order more.', 'source_ids': ['policy']}],
           'sources': [{'source_id': 'policy',
                        'text': 'Order more only if the whole organisation has no stock.'}]}
    result = {'defects': [], 'condition_checks': [{
        'block_index': 0, 'start_line': 0, 'end_line': 0,
        'answer_trigger_lines': [0],
        'explanation': 'The trigger changes the population being checked.',
        'evidence': {'source_id': 'policy', 'start_line': 0, 'end_line': 0},
        'preserves_trigger': False,
    }]}
    check = checked_assessment(job, result)
    assert not check['score'] and check['issues'][0]['kind'] == 'citation'
    assert check['issues'][0]['answer_quote'] == job['blocks'][0]['text']
    result['condition_checks'][0].update(evidence=None, preserves_trigger=True)
    with pytest.raises(AnswerReviewError, match='missing_evidence'):
        checked_assessment(job, result)


@pytest.mark.asyncio
async def test_failed_check_cancels_siblings_and_does_not_start_queued_calls():
    started, cancelled = [], []
    async def judge(job):
        started.append(job)
        if job["kind"] == "grounding" and job["blocks"][0]["index"] == 0:
            await asyncio.sleep(0.02)
            raise ValueError("provider failed")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(job)
            raise
    value = payload()
    inputs = json.loads(value["inputs"])
    for i in range(2, 7):
        inputs["answer_blocks"].append({"index": i, "text": "x", "source_ids": [f"s{i}"]})
    evidence = json.loads(value["context"])
    evidence[0]["result"]["sources"].extend(
        {"source_id": f"s{i}", "text": "x"} for i in range(2, 7))
    value.update(inputs=json.dumps(inputs), context=json.dumps(evidence))
    with pytest.raises(ValueError, match="provider failed"):
        await focused_evaluator(judge_call=judge)(**value)
    assert len(started) == 3
    assert len(cancelled) == 2


@pytest.mark.asyncio
async def test_native_agent_repairs_only_bad_claim_then_checks_assembled_answer():
    import uuid

    from langchain.agents.structured_output import ProviderStrategy
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from test_summarization import CaptureModel

    from goavisa.agent import UserContext, build_agent
    from goavisa.rag_context import dialogue_messages
    from goavisa.schemas import StructuredReply
    from goavisa.settings import get_settings

    source, rid, cid = [str(uuid.uuid4()) for _ in range(3)]
    draft = StructuredReply(blocks=[
        {'text': 'Team A installs it. If absent, procurement is planned.', 'source_ids': [source]},
        {'text': 'Record the handover.', 'source_ids': [source]},
    ]).model_dump()
    calls = []
    async def judge(job):
        calls.append(job)
        result = pass_check(job)
        if job['kind'] == 'grounding' and 'Team A' in job['blocks'][0]['text']:
            result['defects'] = [{'block_index': 0, 'start_line': 0, 'end_line': 0,
                                  'explanation': 'Only the administrator is established.'}]
        return result
    model = CaptureModel(responses=[
        AIMessage(content=json.dumps(draft)),
        AIMessage(content=json.dumps({'changes': [{'target_index': 0,
                   'replacement_text': 'An administrator installs it. '
                                       'If absent, procurement is planned.',
                   'source_ids': [source], 'support': [
                       {'source_id': source, 'start_line': 0, 'end_line': 1}]}]})),
    ])
    agent = build_agent(
        get_settings().model_copy(update={'answer_review_enabled': True,
                                          'focused_answer_review_enabled': True}),
        checkpointer=InMemorySaver(), model=model,
        response_format=ProviderStrategy(StructuredReply),
        review_evaluator=focused_evaluator(judge_call=judge),
    )
    result = await agent.ainvoke({
        'request_id': rid, 'messages': [HumanMessage(content='How?', id=rid)],
        'seen_sources': {source: rid},
        'retrieval': {'request_id': rid, 'intent': {'scope': 'document'}, 'matches': [
            {'source_id': source, 'text': 'An administrator installs it.\n'
             'If absent, procurement is planned.\nRecord the handover.'}]},
    }, {'configurable': {'thread_id': cid}}, context=UserContext('owner', cid))
    assert result['answer_review']['score'] and result['answer_review']['attempts'] == 2
    assert len(model._inputs) == 2
    delivered = dialogue_messages(result['messages'])[-1].content
    assert 'An administrator installs it.' in delivered
    assert 'If absent, procurement is planned.' in delivered
    assert 'Record the handover.' in delivered
    assert '"changes"' not in delivered
