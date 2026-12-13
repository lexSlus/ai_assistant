import json
import uuid
from collections import Counter

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from test_chat_contract import ReplyModel

from goavisa.compound_procedure import reviewed_part_graph
from goavisa.hierarchical_procedure import HierarchicalProcedureMiddleware, task_workflow
from goavisa.section_retrieval import SectionIndex
from goavisa.settings import get_settings


@pytest.mark.asyncio
async def test_tasks_not_folders_define_branches_and_accepted_blocks_survive_assembly():
    ids = [str(uuid.uuid4()) for _ in range(4)]
    rows = [{"document_id": ids[i], "source_id": ids[i+2], "source": f"same_folder/{i}.docx",
             "text": text, "headings": [], "sequence": 0, "total_chunks": 1}
            for i, text in enumerate(["Apply and register", "Obtain permission"])]
    retrieval = {
        "original_query": "Travel and training; which happens first?", "matches": rows,
        "parent_reads": [{"document_id": ids[i], "complete": True} for i in range(2)],
        "query_results": [{"query": task, "source_ids": [ids[i+2]]}
                          for i, task in enumerate(["Travel", "Training"])],
        "task_plan": {"tasks": [{"title": task, "question": task,
                                 "completion_goal": "Only submit the application"}
                                for task in ["Travel", "Training"]],
                      "relation_question": "Which happens first?",
                      "scope": "full_procedures",
                      "shared_requirements": ["actors", "completion"]},
    }
    calls = Counter()

    async def write(value):
        question = value['part_question']
        assert 'original_question' not in value and 'connection_question' not in value
        assert value['conversation_context'] == []
        assert not value['available_sections']
        assert value['task_contract'] == {
            'scope': 'full_procedures', 'requirements': ['actors', 'completion'],
            'overall_request': retrieval['original_query'],
            'assigned_subject': question,
            'separately_answered_subjects': ['Training' if question == 'Travel' else 'Travel'],
            'separately_answered_relation': 'Which happens first?',
        }
        calls[question] += 1
        assert len(value['sources']) == 1
        return {'blocks': [{'text': question, 'source_ids': [value['sources'][0]['source_id']]}]}

    async def patch(value):
        calls['patch'] += 1
        assert value['part_question'] == 'Travel'
        return {'changes': [{'index': 0, 'block': {
            'text': 'Travel AND register', 'source_ids': [ids[2]],
        }}]}

    async def judge(**kwargs):
        request = json.loads(kwargs['inputs'])['resolved_task']['task']
        task = json.loads(kwargs['inputs'])['resolved_task']
        assert task['task_contract']['scope'] == 'full_procedures'
        assert task['task_contract']['overall_request'] == retrieval['original_query']
        assert 'completion_goal' not in task['task_contract']
        calls['review_' + request] += 1
        return {'score': request != 'Travel' or calls['review_Travel'] == 2,
                'comment': 'Registration missing'}

    async def relate(value):
        calls['relation'] += 1
        assert value['question'] == 'Which happens first?'
        assert value['original'] == value['question']
        assert value['dialogue'] == [] and value['available_sections'] == []
        assert len(value['sources']) == 2
        assert value['covered_subjects'] == ['Travel', 'Training']
        assert 'approved_parts' not in value
        assert value['task_contract']['scope'] == 'relationships'
        return {'draft': {'blocks': [{'text': 'Independent procedures', 'source_ids': ids[2:]}]},
                'review': {'score': True, 'comment': ''}}

    graph = task_workflow(
        SectionIndex(retrieval),
        reviewed_part_graph(RunnableLambda(write), judge, RunnableLambda(patch)),
        RunnableLambda(relate),
    )
    result = await graph.ainvoke({'retrieval': retrieval, 'parts': {}})
    assert [b['text'] for b in result['result']['reply']['blocks']] == [
        'Independent procedures', 'Travel AND register', 'Training',
    ]
    assert calls == {'Travel': 1, 'Training': 1, 'review_Travel': 2, 'review_Training': 1,
                     'patch': 1, 'relation': 1}


@pytest.mark.asyncio
@pytest.mark.parametrize('scope,kind,format_,count', [
    ('general', 'answer', 'answer', 2), ('document', 'draft', 'docx', 2),
    ('document', 'table', 'xlsx', 2), ('general', 'conversation_summary', 'answer', 2),
    ('document', 'instruction', 'answer', 1),
])
async def test_noncompound_and_export_routes_are_untouched(scope, kind, format_, count):
    middleware = HierarchicalProcedureMiddleware(None, None)
    result = await middleware.abefore_model({
        'request_id': 'current', 'retrieval': {
            'request_id': 'current', 'intent': {'scope': scope, 'content_kind': kind,
                                             'output_format': format_, 'needs_full_document': True},
            'task_plan': {'tasks': [{}] * count}, 'matches': [{'text': 'Source'}],
        },
    }, None)
    assert result is None


@pytest.mark.asyncio
async def test_single_full_procedure_stays_in_bounded_graph_instead_of_general_loop(monkeypatch):
    doc, sid = str(uuid.uuid4()), str(uuid.uuid4())
    row = {"document_id": doc, "source_id": sid, "source": "policy.docx",
           "text": "Submit and register.", "sequence": 0, "total_chunks": 1}
    draft = {"blocks": [{"text": "Submit and register.", "source_ids": [sid]}]}
    audit = {"aspects": {key: {"finding": "Submission and registration are conveyed."}
                         for key in ["request_scope", "procedure_completion",
                                     "forms_and_responsibilities", "conditions_and_order"]},
             "blocks": {"block_0": {"finding": "Supported by the cited original."}}}
    writer = ReplyModel(profile={"structured_output": True}, responses=[
        AIMessage(content=json.dumps(draft)),
        AIMessage(content="Unexpected extra call"),
    ])
    reviewer = ReplyModel(profile={"structured_output": True}, responses=[
        AIMessage(content=json.dumps(audit)), AIMessage(content="Unexpected extra call"),
    ])
    monkeypatch.setattr("goavisa.hierarchical_procedure.model_for",
                        lambda settings, role="agent": reviewer if role == "review" else writer)
    result = await HierarchicalProcedureMiddleware(
        get_settings(), RunnableLambda(lambda value: []),
    ).abefore_model({"request_id": "current", "retrieval": {
        "request_id": "current", "original_query": "Full procedure",
        "intent": {"scope": "document", "needs_full_document": True,
                   "content_kind": "instruction", "output_format": "answer"},
        "task_plan": {"tasks": [{"title": "Apply", "question": "Full procedure"}],
                      "scope": "full_procedures", "shared_requirements": ["completion"],
                      "relation_question": ""},
        "matches": [row], "parent_reads": [{"document_id": doc, "complete": True}],
        "query_results": [{"query": "Full procedure", "source_ids": [sid]}],
    }}, None)
    assert result["jump_to"] == "end" and result["answer_review"]["score"]
    assert result["structured_response"]["blocks"] == draft["blocks"]
    assert writer.i == 1 and reviewer.i == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('known_total', [True, False])
async def test_catalog_of_complete_document_does_not_hide_unread_source_from_reviewer(known_total):
    doc, sid = str(uuid.uuid4()), str(uuid.uuid4())
    row = {'document_id': doc, 'source_id': sid, 'source': 'policy.docx',
           'sequence': 0, 'total_chunks': 3, 'text': 'First section only'}
    if not known_total:
        row.pop('total_chunks')

    async def write(value):
        return {'blocks': [{'text': 'Evidence is incomplete', 'source_ids': [sid]}],
                'status': 'partial'}

    async def judge(**kwargs):
        context = json.loads(kwargs['context'])
        assert context['incomplete_documents'] == [doc]
        return {'score': True, 'comment': 'Limitation disclosed'}

    result = await reviewed_part_graph(RunnableLambda(write), judge).ainvoke({
        'question': 'Procedure', 'original': 'Procedure', 'sources': [row],
        'available_sections': [{'document_id': doc, 'complete': True}],
        'attempts': 0, 'history': [],
    })
    assert result['draft']['status'] == 'partial'
