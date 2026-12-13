"""One typed research contract, resolved before writing and shared by reader and reviewer.

Search hits are discovery data. Selected governing documents and explicit reader results
define coverage; the answer's citations never choose its own completeness obligations.
"""

import json
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, Field, create_model

from goavisa.model_outcomes import ModelStageError, structured_stage

RESEARCH_SCOPE_RULES = """This response also freezes the scope of document research BEFORE writing.
For a request explaining how to accomplish something, return research_operations: one per
independent requested action, with its user's intended outcome, focused query and the original
document IDs that DIRECTLY GOVERN that action. A short informal how-to still needs an operation.
For definitions, narrow factual follow-ups, drafting alone, formatting and ordinary conversation,
use research_operations=[]. Do not invent operations because documents mention them.

Use the original clauses to select primary_document_ids, not just overlapping subject words.
Document openings marked preview_only establish document purpose but do not establish full
reading. Compare that purpose with the user's requested action before choosing a procedure.
Distinguish performing the requested action from a separate operation that mentions the same
resource but has a different trigger or purpose. Select its governing procedure, not every
related document, inventory, approving order or form found by search. Multiple governing
documents are allowed when their rules are necessary for the requested action. Use unresolved
if the initial evidence does not identify the governing action. Do not
invent document IDs. Relevant referenced forms will be read by the agent from the catalog.
For EACH supplied document, identify its governed_action from its original and classify its
relation to this operation: governs_requested_action, required_dependency, supporting_information,
separate_operation, or unresolved. Set governed_action=null for descriptive/reference data;
do not invent an operation such as 'determine the data' to turn a table into a procedure.
Supporting information stays available for discovery and targeted reading; it does not require
full procedural extraction. A required_dependency is another mandatory OPERATION, not a source
of potentially useful facts or numbers. Supply evidence_source_ids from THAT document.
A required_dependency also needs
dependency_source_ids establishing that the requested process requires this other operation;
shared equipment or a hypothetical later use is not such evidence. Without that connecting
rule choose separate_operation or unresolved. Do not output primary_document_ids: the server
derives them only from governing and evidenced dependency decisions. Preserve the
user's intended result: obtaining a resource and connecting/operating it are different actions.
When no clause establishes a governing document, leave its selection unresolved; do not use
search rank alone as confirmation. Evidence confirms the document choice, never invents a task.

The outcome describes the user's goal, not an invented list of policy requirements. Within
the selected procedure the writer must cover prerequisites, conditional alternatives and
mandatory handover/records through completion; selecting a scope must not remove those duties.
This is task/source selection, not an answer, checklist extraction or a relevance verdict
about the whole corpus. The server derives full-document reading and search_queries from
these operations; do not output an independent needs_full_document flag.
"""


class SelectionEvidence(BaseModel):
    source_id: str


class ResearchOperation(BaseModel):
    request: str = Field(min_length=1, description="One action actually requested by the user.")
    outcome: str = Field(min_length=1, description="User's intended result of this action.")
    query: str = Field(min_length=1, description="Focused research query for this action.")
    primary_document_ids: list[str] = Field(max_length=4)
    selection_evidence: list[SelectionEvidence] = Field(max_length=8)


def contract_schema(base, document_ids, source_ids=(), source_documents=None):
    known = tuple(dict.fromkeys(document_ids))
    known_sources = tuple(dict.fromkeys(source_ids))
    config = ConfigDict(extra='forbid')
    decisions = {}
    for i, did in enumerate(known):
        own = tuple(sid for sid in known_sources
                    if source_documents is None or source_documents.get(sid) == did)
        decisions[did] = (create_model(f'DocumentRelation{i}', __config__=config,
            governed_action=(str | None, Field(description=
                'Action governed by this original; null for descriptive/reference data.')),
            relation=(Literal['governs_requested_action', 'required_dependency',
                              'supporting_information', 'separate_operation', 'unresolved'], ...),
            evidence_source_ids=(list[Literal[own]] if own else list[str],
                                 Field(min_length=1 if own else 0, max_length=4 if own else 0)),
            dependency_source_ids=(list[Literal[known_sources]] if known_sources else list[str],
                                   Field(max_length=4 if known_sources else 0, description=
                'Original connecting this action to a required dependency; otherwise [].')),
            reason=(str, Field(min_length=1))), ...)
    documents = create_model('OperationDocuments', __config__=config, **decisions)
    operation = create_model('BoundResearchOperation', __config__=config, **{
        name: (value.annotation, value) for name, value in ResearchOperation.model_fields.items()
        if name not in {'primary_document_ids', 'selection_evidence'}
    }, documents=(documents, ...))
    return create_model('ScopedResearchRequest', **{
        name: (value.annotation, value) for name, value in base.model_fields.items()
        if name not in {'needs_full_document', 'search_queries'}
    }, research_operations=(list[operation], Field(max_length=4)))


def normalize_contract(value):
    result = value.model_dump() if isinstance(value, BaseModel) else dict(value)
    operations = result.get('research_operations', [])
    for operation in operations:
        if 'documents' not in operation:
            continue  # Read existing normalized checkpoints without inventing new decisions.
        primary, evidence = [], []
        for did, decision in operation['documents'].items():
            relation = decision['relation']
            if relation not in {'governs_requested_action', 'required_dependency'}:
                continue
            if (not decision['governed_action'] or not decision['evidence_source_ids']
                    or relation == 'required_dependency'
                    and not decision['dependency_source_ids']):
                raise ModelStageError('query', 'unsupported_document_selection',
                                      {'document_id': did})
            primary.append(did)
            evidence.extend({'source_id': sid} for sid in decision['evidence_source_ids'])
        operation['primary_document_ids'] = primary
        operation['selection_evidence'] = evidence
    if result.get('scope') == 'general':
        operations = []
    if operations:
        result['content_kind'] = 'instruction'
    result['research_operations'] = operations
    result['needs_full_document'] = result.get('scope') in {'document', 'mixed'} and (
        bool(operations) or result.get('content_kind') == 'instruction'
    )
    result['search_queries'] = ([operation['query'] for operation in operations]
                                if operations else [result['search_query']]
                                if result.get('scope') != 'general' else [])
    return result


def scoped_classifier(model, base, prompt):
    messages = list(prompt.messages)
    # Remove the obsolete independent boolean instruction from the legacy common prompt.
    text = messages[0].prompt.template
    text = text.replace(
        'Set needs_full_document for requests explaining how to perform an\n'
        'internal process, including compound requests for procedure plus sample. Set false for\n'
        'format-only follow-ups, general conversation and narrow factual questions.',
        'Derive research operations from the actual requested action.',
    )
    scoped_prompt = ChatPromptTemplate.from_messages([
        ('system', text + '\n' + RESEARCH_SCOPE_RULES), *messages[1:],
    ])

    async def resolve(inputs):
        sources = json.loads(inputs['workspace_evidence'])
        schema = contract_schema(base, [row['document_id'] for row in sources
                                        if row.get('document_id')],
                                 [row['source_id'] for row in sources if row.get('source_id')],
                                 {row['source_id']: row.get('document_id') for row in sources})
        chain = scoped_prompt | structured_stage(model, schema, "query")
        result = normalize_contract(await chain.ainvoke(inputs))
        originals = {r['source_id']: r for r in sources}
        for operation in result['research_operations']:
            supported = set()
            valid = []
            for basis in operation['selection_evidence']:
                original = originals.get(basis['source_id'])
                if original and original.get('document_id'):
                    supported.add(original['document_id'])
                    valid.append({'source_id': basis['source_id']})
            operation['selection_evidence'] = valid
            operation['primary_document_ids'] = [
                doc for doc in operation['primary_document_ids'] if doc in supported
            ]
        return result

    return RunnableLambda(resolve)


def select_parents(intent, query_results):
    """Explicit source binding wins; discovery fallback represents every requested action."""
    operations = intent.get('research_operations', [])
    parents, assignments = [], []
    for index, results in enumerate(query_results):
        operation = operations[index] if index < len(operations) else {}
        ids = list(operation.get('primary_document_ids', []))
        parents.extend(ids)
        assignments.append({**operation, 'primary_document_ids': ids,
                            'candidate_document_ids': list(dict.fromkeys(
                                doc.metadata['document_id'] for doc in results
                                if doc.metadata.get('document_id'))),
                            'selection': 'task_resolver' if operation.get('primary_document_ids')
                            else 'discovery'})
    return list(dict.fromkeys(parents)), assignments


def coverage_sources(sources, evidence, contract):
    """Discovery does not create duties; explicit reads can add supporting rules and forms."""
    if not contract or contract.get('version') != 1:
        return sources  # Existing checkpoints and non-procedure questions retain their review.
    primary = set(contract.get('primary_document_ids', []))
    if not primary:
        return sources  # An unresolved topic must not get vacuous completeness approval.
    explicit_ids = set()

    def visit(value):
        if isinstance(value, dict):
            if value.get('source_id'):
                explicit_ids.add(value['source_id'])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for item in evidence:
        if item.get('tool') not in {'read_document', 'read_documents', 'read_sources',
                                    'read_sections', 'read_context'}:
            continue
        result = item.get('result', {})
        if isinstance(result, str):
            result = json.loads(result)
        visit(result)
    return [source for source in sources if source.get('document_id') in primary
            or source['source_id'] in explicit_ids]
