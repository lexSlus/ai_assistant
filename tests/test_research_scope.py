import json
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from goavisa.focused_review import build_jobs
from goavisa.rag_context import DocumentContextMiddleware
from goavisa.research_scope import contract_schema, normalize_contract, select_parents


def intent():
    return normalize_contract({
        'scope': 'document', 'task': 'How do I obtain a resource?', 'content_kind': 'answer',
        'search_query': 'get resource', 'research_operations': [{
            'request': 'Obtain a resource', 'outcome': 'Resource issued for use',
            'query': 'Resource issue procedure', 'primary_document_ids': ['issue-policy'],
        }],
    })


def test_operations_drive_reading_and_queries_in_one_contract():
    value = intent()
    assert value['needs_full_document'] and value['content_kind'] == 'instruction'
    assert value['search_queries'] == ['Resource issue procedure']
    assert not normalize_contract({**value, 'scope': 'general', 'content_kind': 'answer'})[
        'needs_full_document']
    assert not normalize_contract({**value, 'scope': 'general', 'content_kind': 'instruction'})[
        'needs_full_document']


def test_native_schema_cannot_invent_document_ids_or_independent_reading_flags():
    class BaseScope(BaseModel):
        task: str
        needs_full_document: bool
        search_queries: list[str]
    schema = contract_schema(BaseScope, ['known'])
    assert 'needs_full_document' not in schema.model_fields
    assert 'search_queries' not in schema.model_fields
    with pytest.raises(ValidationError):
        schema.model_validate({'task': 'a', 'research_operations': [{
            'request': 'a', 'outcome': 'b', 'query': 'q', 'primary_document_ids': ['invented'],
        }]})


def test_large_scoped_procedure_is_partitioned_without_losing_original_requirements():
    sources = [{'source_id': str(i), 'document_id': 'governing', 'sequence': i,
                'text': f'Clause {i}: ' + 'x' * 3000} for i in range(5)]
    jobs = build_jobs({'answer_blocks': [], 'research_scope': {
        'version': 1, 'primary_document_ids': ['governing'],
    }}, [{'tool': 'initial_retrieval', 'result': {'matches': sources}}])
    windows = [job['sources'] for job in jobs if job['kind'] == 'completeness']
    assert len(windows) == 3
    assert [s for window in windows for s in window] == sources
    assert all(sum(len(s['text']) for s in window) <= 8000 for window in windows)


def test_multiple_actions_keep_selected_parents_and_unknown_action_discovery():
    plan = intent()
    plan['research_operations'].append({'request': 'Second action', 'outcome': 'Second result',
                                        'query': 'second', 'primary_document_ids': []})
    results = [[Document(page_content='Related', metadata={'document_id': 'related'})],
               [Document(page_content='New', metadata={'document_id': 'discovered'})]]
    parents, assignments = select_parents(plan, results)
    assert parents == ['issue-policy', 'discovered']
    assert [a['selection'] for a in assignments] == ['task_resolver', 'discovery']


@pytest.mark.asyncio
async def test_reader_loads_governing_parent_including_uncited_completion():
    read = []
    async def reader(args):
        read.append(args['document_id'])
        return [{'document_id': args['document_id'], 'source_id': f'rule-{n}',
                 'source': 'Issue/Policy', 'text': text, 'sequence': n, 'total_chunks': 2}
                for n, text in enumerate(['Apply.', 'Record the handover.'])]
    async def lookup(_):
        return [{'source_id': 'related-hit', 'document_id': 'related', 'text': 'Other process.'},
                {'source_id': 'rule-0', 'document_id': 'issue-policy', 'text': 'Apply.'}]
    middleware = DocumentContextMiddleware(
        FakeListChatModel(responses=['unused']), lookup, 'publication',
        scope_classifier=RunnableLambda(lambda _: intent()),
        document_reader=RunnableLambda(reader), scoped_research=True,
    )
    update = await middleware.abefore_agent(
        {'request_id': 'turn', 'messages': [HumanMessage(content='How?', id='turn')]},
        SimpleNamespace(context=SimpleNamespace(publication_id='publication')),
    )
    assert read == ['issue-policy']
    assert update['retrieval']['research_scope']['primary_document_ids'] == ['issue-policy']
    assert any(r['text'] == 'Record the handover.' for r in update['retrieval']['matches'])
    assert 'related-hit' in update['seen_sources']  # Discovery is retained, not erased.


def test_completeness_uses_scope_and_reads_but_grounding_uses_exact_citations():
    sources = [
        {'source_id': 'rule', 'document_id': 'primary', 'text': 'Apply.'},
        {'source_id': 'completion', 'document_id': 'primary', 'text': 'Record the handover.'},
        {'source_id': 'other', 'document_id': 'related', 'text': 'Independent process.'},
        {'source_id': 'form', 'document_id': 'form-doc', 'text': 'Fields and signature.'},
    ]
    inputs = {'answer_blocks': [{'index': 0, 'text': 'Answer', 'source_ids': ['other']}],
              'research_scope': {'version': 1, 'primary_document_ids': ['primary']}}
    evidence = [{'tool': 'initial_retrieval', 'result': {'matches': sources}},
                {'tool': 'read_document', 'result': json.dumps([sources[-1]])}]
    jobs = build_jobs(inputs, evidence)
    assert [s['source_id'] for s in jobs[0]['sources']] == ['other']
    checked = {s['source_id'] for j in jobs if j['kind'] == 'completeness' for s in j['sources']}
    assert checked == {'rule', 'completion', 'form'}
    inputs['answer_blocks'][0]['source_ids'] = ['rule']
    assert {s['source_id'] for j in build_jobs(inputs, evidence) if j['kind'] == 'completeness'
            for s in j['sources']} == checked
