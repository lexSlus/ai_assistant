"""Regression: clarifying one form field must not delete a conditional procurement step."""

import json
import uuid

import pytest

from goavisa.answer_revisions import apply_revisions, revision_targets
from goavisa.schemas import StructuredReply


def fixture():
    source = str(uuid.uuid4())
    draft = StructuredReply(blocks=[
        {"text": "1. Вкажіть **кабінет/місце розміщення** та телефон.\n"
                 "2. Підписує керівник.\n3. Якщо техніки немає, ІТ планує закупівлю.",
         "source_ids": [source]},
        {"text": "Після видачі ведеться облік.", "source_ids": [source]},
    ]).model_dump()
    evidence = [{"source_id": source, "text": "Номер кабінету та адреса розміщення.\n"
                 "Якщо техніки немає, ІТ планує закупівлю.\nПісля видачі ведеться облік."}]
    assessment = {
        "reasoning": "Fields need precision", "scope": "document",
        "citation_checks": ["unsupported", "supported"], "user_action_claims": [],
        "issues": [{"kind": "completeness", "explanation": "Specify both location fields",
                    "source_id": source, "evidence_quote": "Номер кабінету та адреса розміщення.",
                    "block_index": 0, "answer_quote": "**кабінет/місце розміщення**"}],
    }
    review = {"checks": {"grounding": {"assessment": assessment}}}
    return draft, evidence, assessment, review


def test_local_edit_preserves_all_other_steps_and_does_not_mutate_checkpoint():
    draft, evidence, _, review = fixture()
    before = json.dumps(draft, ensure_ascii=False)
    targets = revision_targets(review, draft, evidence)
    result = apply_revisions(draft, targets, {"changes": [{
        "target_index": 0, "replacement_text": "**номер кабінету та адресу**",
        "source_ids": [evidence[0]["source_id"]],
    }]}, [evidence[0]["source_id"]])
    assert "Якщо техніки немає, ІТ планує закупівлю." in result.blocks[0].text
    assert result.blocks[1].model_dump() == draft["blocks"][1]
    assert "номер кабінету та адресу" in result.blocks[0].text
    assert json.dumps(draft, ensure_ascii=False) == before


@pytest.mark.parametrize("defect", ["ambiguous", "invented_evidence", "overlap", "scope"])
def test_unsafe_targets_use_existing_full_repair_instead(defect):
    draft, evidence, assessment, review = fixture()
    issue = assessment["issues"][0]
    if defect == "ambiguous":
        draft["blocks"][0]["text"] += issue["answer_quote"]
    elif defect == "invented_evidence":
        issue["evidence_quote"] = "Notify a fictional approver first."
    elif defect == "overlap":
        assessment["issues"].append(dict(issue))
    else:
        issue["kind"] = "request"
    assert revision_targets(review, draft, evidence) == []


@pytest.mark.parametrize("defect", ["unknown_source", "unknown_target", "stale", "duplicate"])
def test_bad_writer_patch_cannot_escape_review_targets(defect):
    draft, evidence, _, review = fixture()
    targets = revision_targets(review, draft, evidence)
    change = {"target_index": 0, "replacement_text": "Exact fields",
              "source_ids": [evidence[0]["source_id"]]}
    value = {"changes": [change]}
    if defect == "unknown_source":
        change["source_ids"] = [str(uuid.uuid4())]
    elif defect == "unknown_target":
        change["target_index"] = 5
    elif defect == "stale":
        draft["blocks"][0]["text"] = "A changed baseline"
    else:
        value["changes"].append(dict(change))
    with pytest.raises(ValueError):
        apply_revisions(draft, targets, value, [evidence[0]["source_id"]])


def test_missing_step_is_appended_without_rewriting_existing_answer():
    draft, evidence, assessment, review = fixture()
    assessment["issues"][0].update(block_index=None, answer_quote="")
    targets = revision_targets(review, draft, evidence)
    result = apply_revisions(draft, targets, {"changes": [{
        "target_index": 0, "replacement_text": "Read the form fields.",
        "source_ids": [evidence[0]["source_id"]],
    }]}, [evidence[0]["source_id"]])
    assert result.model_dump()["blocks"][:-1] == draft["blocks"]


def test_partial_changes_preserve_citations_for_untouched_claims():
    draft, evidence, _, review = fixture()
    form, policy = evidence[0]['source_id'], str(uuid.uuid4())
    draft['blocks'][0]['source_ids'] = [form, policy]
    targets = revision_targets(review, draft, evidence)
    result = apply_revisions(draft, targets, {'changes': [{
        'target_index': 0, 'replacement_text': '**номер кабінету та адресу**',
        'source_ids': [form],
    }]}, [form, policy])
    assert result.blocks[0].source_ids == [form, policy]
    assert 'Якщо техніки немає' in result.blocks[0].text


def test_full_block_replacement_can_remove_obsolete_citations():
    draft, evidence, _, _ = fixture()
    old, new = evidence[0]['source_id'], str(uuid.uuid4())
    text = draft['blocks'][0]['text']
    targets = [{'block_index': 0, 'start': 0, 'end': len(text), 'original_text': text}]
    result = apply_revisions(draft, targets, {'changes': [{
        'target_index': 0, 'replacement_text': 'A corrected whole block.', 'source_ids': [new],
    }]}, [old, new])
    assert result.blocks[0].source_ids == [new]


@pytest.mark.parametrize("repair", ["paraphrase", "invented_line", "wrong_source", "valid_quote"])
def test_citation_repair_requires_original_evidence_instead_of_another_guess(repair):
    draft, evidence, assessment, review = fixture()
    assessment['issues'][0].update(kind='citation', source_id=None, evidence_quote='')
    review['checks']['focused'] = {}
    targets = revision_targets(review, draft, evidence)
    change = {'target_index': 0, 'replacement_text': 'Somewhere appropriate',
              'source_ids': [evidence[0]['source_id']]}
    if repair != 'paraphrase':
        change['quote'] = {'source_id': evidence[0]['source_id'], 'start_line': 0, 'end_line': 0}
    if repair == 'invented_line':
        change['quote']['end_line'] = 100
    elif repair == 'wrong_source':
        change['quote']['source_id'] = str(uuid.uuid4())
    if repair == 'valid_quote':
        result = apply_revisions(draft, targets, {'changes': [change]},
                                 change['source_ids'], evidence=evidence)
        assert '«Номер кабінету та адреса розміщення.»' in result.blocks[0].text
        assert 'Якщо техніки немає, ІТ планує закупівлю.' in result.blocks[0].text
    else:
        with pytest.raises(ValueError, match='source_bound|reference_'):
            apply_revisions(draft, targets, {'changes': [change]},
                            change['source_ids'], evidence=evidence)


def test_repair_can_quote_original_read_after_failed_review_without_copying_evidence_state():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from goavisa.answer_review import current_source_evidence

    draft, evidence, assessment, review = fixture()
    assessment['issues'][0].update(kind='citation', source_id=None, evidence_quote='')
    review['checks']['focused'] = {}
    targets = revision_targets(review, draft, evidence)
    rid, sid = str(uuid.uuid4()), evidence[0]['source_id']
    state = {'request_id': rid, 'messages': [
        HumanMessage(content='How?', id=rid),
        AIMessage(content='', tool_calls=[{'name': 'read_sources', 'id': 'new-read',
                                          'args': {'source_ids': [sid]}}]),
        ToolMessage(name='read_sources', tool_call_id='new-read', content=json.dumps(evidence)),
    ]}
    result = apply_revisions(draft, targets, {'changes': [{
        'target_index': 0, 'replacement_text': '', 'source_ids': [sid],
        'quote': {'source_id': sid, 'start_line': 0, 'end_line': 0},
    }]}, [sid], evidence=current_source_evidence(state))
    assert '«Номер кабінету та адреса розміщення.»' in result.blocks[0].text


def test_rewording_an_unsupported_claim_requires_literal_support_then_full_semantic_review():
    draft, evidence, assessment, review = fixture()
    assessment['issues'][0].update(kind='citation', source_id=None, evidence_quote='')
    review['checks']['focused'] = {}
    targets = revision_targets(review, draft, evidence)
    sid = evidence[0]['source_id']
    change = {'target_index': 0, 'replacement_text': '**номер кабінету та адресу**',
              'source_ids': [sid], 'support': [{'source_id': sid, 'start_line': 0, 'end_line': 0}]}
    result = apply_revisions(draft, targets, {'changes': [change]}, [sid], evidence)
    assert 'номер кабінету та адресу' in result.blocks[0].text
    change['support'][0]['end_line'] = 100
    with pytest.raises(ValueError, match='reference_invalid'):
        apply_revisions(draft, targets, {'changes': [change]}, [sid], evidence)


def test_repair_projection_keeps_task_and_new_read_once_without_full_research_history():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from goavisa.answer_review import revision_messages

    draft, evidence, _, review = fixture()
    sid = evidence[0]['source_id']
    messages = [HumanMessage(content='Old unrelated discussion', id='old'),
                HumanMessage(content='How?', id='request'),
                AIMessage(content=json.dumps(draft), id='draft'),
                AIMessage(content='', tool_calls=[{'id': 'read', 'name': 'read_sources',
                                                   'args': {'source_ids': [sid]}}]),
                ToolMessage(content=json.dumps(evidence), name='read_sources', tool_call_id='read')]
    state = {'messages': messages, 'request_id': 'request', 'answer_review': {
        'draft': draft, 'draft_message_id': 'draft',
        'repair_targets': revision_targets(review, draft, evidence),
    }, 'retrieval': {'request_id': 'request', 'intent': {'task': 'Fill exact fields'}}}
    projected = revision_messages(state, messages)
    payload = json.loads(projected[0].content)
    assert payload['resolved_task']['task'] == 'Fill exact fields'
    assert payload['original_sources'] == [{'source_id': sid, 'lines': {
        str(i): text for i, text in enumerate(evidence[0]['text'].splitlines())}}]
    assert projected[1].tool_calls[0]['id'] == projected[2].tool_call_id == 'read'
    assert 'Old unrelated discussion' not in str(projected)
    assert str(projected).count('Номер кабінету та адреса розміщення.') == 1


@pytest.mark.asyncio
async def test_output_reserve_applies_only_to_active_native_correction():
    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain.agents.structured_output import ProviderStrategy
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    from goavisa.answer_review import SourceReviewMiddleware

    draft, evidence, _, review = fixture()
    state = {'request_id': 'request', 'messages': [HumanMessage(content='How?', id='request'),
             AIMessage(content=json.dumps(draft), id='draft')], 'retrieval': {
                 'request_id': 'request', 'matches': evidence}}
    request = ModelRequest(model=FakeListChatModel(responses=['unused']),
                           messages=state['messages'], state=state, runtime=None,
                           tools=[], response_format=ProviderStrategy(StructuredReply),
                           system_message=SystemMessage(content='Research phase instructions'),
                           model_settings={'max_completion_tokens': 4096})
    captured = []
    async def handler(actual):
        captured.append(actual)
        return ModelResponse(result=[AIMessage(content='')])
    middleware = SourceReviewMiddleware(None, local_revisions=True,
                        revision_model_settings={'max_completion_tokens': 12288,
                                                 'reasoning': {'effort': 'low'}})
    await middleware.awrap_model_call(request, handler)
    assert captured[-1].model_settings['max_completion_tokens'] == 4096
    assert 'reasoning' not in captured[-1].model_settings
    state['answer_review'] = {'request_id': 'request', 'score': False, 'attempts': 1,
        'draft': draft, 'draft_message_id': 'draft',
        'repair_targets': revision_targets(review, draft, evidence)}
    await middleware.awrap_model_call(request, handler)
    assert captured[-1].model_settings['max_completion_tokens'] == 12288
    assert captured[-1].model_settings['reasoning'] == {'effort': 'low'}
    assert 'Research phase instructions' not in captured[-1].system_message.content


def test_citation_repairs_bind_complete_list_item_and_merge_its_defects():
    draft, evidence, assessment, review = fixture()
    draft['blocks'][0]['text'] = (
        '1. Keep this step.\n'
        '2. After submission Team A approves it. If absent, procurement follows.\n'
        '3. Keep the final step.'
    )
    issue = assessment['issues'][0]
    issue.update(kind='citation', source_id=None, evidence_quote='', answer_quote='Team A')
    assessment['issues'].append({**issue, 'answer_quote': 'approves it.',
                                 'explanation': 'The decision action is not established.'})
    review['checks']['focused'] = {}
    targets = revision_targets(review, draft, evidence)
    assert len(targets) == 1
    assert targets[0]['original_text'] == (
        'After submission Team A approves it. If absent, procurement follows.')
    assert targets[0]['defective_quotes'] == ['Team A', 'approves it.']
    result = apply_revisions(draft, targets, {'changes': [{
        'target_index': 0, 'replacement_text': 'If absent, procurement follows.',
        'source_ids': [evidence[0]['source_id']], 'support': [{
            'source_id': evidence[0]['source_id'], 'start_line': 1, 'end_line': 1,
        }],
    }]}, [evidence[0]['source_id']], evidence)
    assert result.blocks[0].text == (
        '1. Keep this step.\n2. If absent, procurement follows.\n3. Keep the final step.')


