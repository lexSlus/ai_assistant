import asyncio
import json

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from goavisa.hierarchical_procedure import operation_planner
from goavisa.procedure_review import evidence_contains, procedure_evaluator, review_windows


def test_evidence_normalization_ignores_presentation_but_not_changed_duties():
    assert evidence_contains('Briefing **before** starting work.', 'Briefing before starting work.')
    assert not evidence_contains('Briefing **before** starting work.',
                                 'Briefing after starting work.')
    assert not evidence_contains('Applicant signs the form.', 'Applicant signs a form.')


@pytest.mark.asyncio
async def test_fixed_operation_fields_cannot_collapse_two_actions_or_drop_relation():
    class Model:
        def with_structured_output(self, schema, **kwargs):
            assert set(schema.model_fields) == {
                'scope', 'shared_requirements', 'operation_0', 'operation_1',
            }
            result = {'scope': 'full_procedures', 'shared_requirements': ['forms'],
                      'operation_0': 'Arrange travel including the return report',
                      'operation_1': 'Register for training; explain paid options'}
            with pytest.raises(ValidationError):
                schema.model_validate({k: v for k, v in result.items() if k != 'operation_1'})
            return RunnableLambda(lambda value: schema.model_validate(result))

    result = await operation_planner(Model()).ainvoke({
        'query': 'Travel and training', 'task': 'Attend an event',
        'requested_operations': [{'action': 'Arrange', 'subject': 'travel'},
                                 {'action': 'Register', 'subject': 'training'}],
        'requested_relation': 'Which happens first?',
    })
    assert len(result.tasks) == 2 and result.tasks[1].title == 'Register: training'
    assert result.relation_question == 'Which happens first?'
    assert 'paid options' in result.queries[1]


def sources(count):
    return [{'source_id': f's{i}', 'document_id': 'd', 'source': 'policy.docx',
             'text': f'Original clause {i}.'} for i in range(count)]


def test_windows_cover_every_original_once_and_keep_all_support_for_assigned_blocks():
    rows = sources(5)
    blocks = [{'text': 'Both conditions', 'source_ids': ['s0', 's4']},
              {'text': 'Another claim', 'source_ids': ['s3']},
              {'text': 'Uncited claim', 'source_ids': []}]
    windows = review_windows(rows, blocks, max_excerpts=2)
    assert [s for w in windows for s in w['coverage_sources']] == rows
    assert [s['source_id'] for s in windows[0]['sources']] == ['s0', 's1', 's4']
    assert windows[0]['grounding_block_indices'] == [0, 2]
    assert windows[1]['grounding_block_indices'] == [1]
    assert sorted(i for w in windows for i in w['grounding_block_indices']) == [0, 1, 2]
    large = [{**rows[0], 'text': 'Original' * 2000}]
    assert review_windows(large, [], max_source_chars=100)[0]['sources'] == large


@pytest.mark.asyncio
async def test_batched_review_covers_all_sources_and_rechecks_only_affected_windows(monkeypatch):
    active, maximum, calls = 0, 0, []

    def make_judge(**options):
        async def judge(**payload):
            nonlocal active, maximum
            context = json.loads(payload['context'])
            active += 1
            maximum = max(maximum, active)
            calls.append([s['source_id'] for s in context['audit_slots'].values()])
            await asyncio.sleep(.01)
            active -= 1
            return {'coverage': {k: {'role': 'background', 'reason': 'Reference metadata',
                                    'requirements': []} for k in context['audit_slots']},
                    'issues': []}
        return judge

    monkeypatch.setattr('goavisa.procedure_review.create_async_llm_as_judge', make_judge)
    rows = sources(50)
    blocks = [{'text': f'Claim {i}', 'source_ids': [s['source_id']]} for i, s in enumerate(rows)]
    inputs = {'resolved_task': {'task': 'Instructions'}, 'answer_blocks': blocks}
    evaluator = procedure_evaluator(None)
    value = {'inputs': json.dumps(inputs), 'outputs': '{}',
             'context': json.dumps({'sources': rows})}
    result = await evaluator(**value)
    assert result['score'] and maximum == 3
    assert [sid for call in calls for sid in call] == [s['source_id'] for s in rows]
    assert len(result['checks']['procedure_audit']['coverage']) == 50
    blocks[0]['text'] = 'Corrected claim'
    calls.clear()
    result = await evaluator(**{**value, 'inputs': json.dumps(inputs)},
                             previous_review=result, changed_block_indices=[0])
    assert len(calls) == 1 and calls[0] == [s['source_id'] for s in rows[:12]]
    assert sum(w.get('reused_after_block_patch', False)
               for w in result['checks']['procedure_windows']) == 4


@pytest.mark.asyncio
async def test_one_failed_window_rejects_combined_review(monkeypatch):
    def make_judge(**options):
        async def judge(**payload):
            context = json.loads(payload['context'])
            slots = context['audit_slots']
            coverage = {k: {'role': 'background', 'reason': 'Metadata', 'requirements': []}
                        for k in slots}
            for key, source in slots.items():
                if source['source_id'] == 's12':
                    coverage[key] = {'role': 'operative_rules', 'reason': 'Uncovered action',
                                     'requirements': [{
                                        'evidence_lines': [0],
                                        'basis': 'operative_rule', 'answer_block': None,
                                        'answer_lines': [],
                                        'missing_detail': 'Completion missing'}]}
            return {'coverage': coverage, 'issues': []}
        return judge

    monkeypatch.setattr('goavisa.procedure_review.create_async_llm_as_judge', make_judge)
    result = await procedure_evaluator(None)(
        inputs=json.dumps({'resolved_task': {'task': 'Instructions'}, 'answer_blocks': []}),
        outputs='{}', context=json.dumps({'sources': sources(13)}),
    )
    assert not result['score'] and 'Completion missing' in result['comment']
    assert len(result['checks']['procedure_audit']['coverage']) == 13


@pytest.mark.asyncio
async def test_failed_window_cancels_other_framework_tasks_before_return(monkeypatch):
    from goavisa.answer_review import AnswerReviewError

    active, started = 0, 0

    def make_judge(**options):
        async def judge(**payload):
            nonlocal active, started
            active += 1
            started += 1
            first = next(iter(json.loads(payload['context'])['audit_slots'].values()))['source_id']
            try:
                if first == 's0':
                    await asyncio.sleep(.02)
                    raise AnswerReviewError('invalid_audit')
                await asyncio.sleep(10)
            finally:
                active -= 1
        return judge

    monkeypatch.setattr('goavisa.procedure_review.create_async_llm_as_judge', make_judge)
    with pytest.raises(AnswerReviewError, match='invalid_audit'):
        await procedure_evaluator(None)(
            inputs=json.dumps({'resolved_task': {'task': 'Instructions'}, 'answer_blocks': []}),
            outputs='{}', context=json.dumps({'sources': sources(60)}),
        )
    assert active == 0
    count = started
    await asyncio.sleep(.03)
    assert started == count


@pytest.mark.asyncio
async def test_cancellation_through_real_openevals_and_native_agent_judge():
    import re

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send
    from test_chat_contract import ReplyModel

    from goavisa.response_schema import PhaseAwareJudge

    class BlockingModel(ReplyModel):
        active: int = 0
        started: int = 0

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            self.active += 1
            self.started += 1
            try:
                text = messages[-1].content
                context = json.loads(re.search(
                    r'<original_evidence>(.*?)</original_evidence>', text, re.S,
                ).group(1))
                slots = context['audit_slots']
                task = json.loads(re.search(r'<task>(.*?)</task>', text, re.S).group(1))
                if (slots['source_0']['source_id'] != 's0'
                        or task['resolved_task']['task'] != 'Apply 0'):
                    await asyncio.sleep(10)
                else:
                    await asyncio.sleep(.05)
                coverage = {k: {'role': 'background', 'reason': 'Metadata', 'requirements': []}
                            for k in slots}
                coverage['source_0'] = {
                    'role': 'operative_rules', 'reason': 'Duty', 'requirements': [{
                        'evidence_lines': [999], 'basis': 'operative_rule', 'answer_block': None,
                        'answer_lines': [], 'missing_detail': 'Missing',
                    }],
                }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content=json.dumps({'coverage': coverage, 'issues': []}),
                ))])
            finally:
                self.active -= 1

    model = BlockingModel(profile={'structured_output': True}, responses=[])
    judge = procedure_evaluator(PhaseAwareJudge(delegate=model))

    async def review(state):
        await judge(inputs=json.dumps({'resolved_task': {'task': f"Apply {state['branch']}"},
                                       'answer_blocks': []}),
                    outputs='{}', context=json.dumps({'sources': sources(60)}))
        return state

    graph = StateGraph(dict)
    graph.add_node('review', review)
    graph.add_conditional_edges(START, lambda state: [
        Send('review', {'branch': i}) for i in range(3)
    ])
    graph.add_edge('review', END)
    graph = graph.compile(checkpointer=InMemorySaver())
    with pytest.raises(ValidationError, match='evidence_lines'):
        await graph.ainvoke({}, config={'configurable': {'thread_id': 'cancel-real-judge'}})
    assert model.active == 0
    count = model.started
    await asyncio.sleep(.05)
    assert model.started == count
