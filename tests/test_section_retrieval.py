"""Parent expansion must preserve conditions, source identities and publication scope."""

import uuid

import pytest

from goavisa.section_retrieval import SectionIndex


@pytest.mark.asyncio
async def test_parent_retrieval_keeps_all_clauses_and_scope_without_fetching_unrelated_sections():
    doc = str(uuid.uuid4())
    rows = [{"source_id": str(uuid.uuid4()), "document_id": doc, "source": "policy.docx",
             "sequence": i, "text": text, "headings": [heading], "total_chunks": 4}
            for i, (text, heading) in enumerate([
                ("Submit request", "Connection"), ("AND obtain approval", "Connection"),
                ("Record completion", "Connection"), ("Remote access only", "Remote"),
            ])]
    snapshot = {"matches": rows, "parent_reads": [{"document_id": doc, "complete": True}],
                "query_results": [{"query": "Connection", "source_ids": [rows[0]["source_id"],
                                                                           rows[1]["source_id"]]}]}
    index = SectionIndex(snapshot)
    result = await index.retrieve("Connection")
    assert len(result) == 1
    assert result[0].metadata["sources"] == rows[:3]
    assert result[0].metadata["complete"]
    assert result[0].page_content == "Submit request\n\nAND obtain approval\n\nRecord completion"
    assert len(index.catalog()) == 2
    remote = next(k for k, d in index.sections.items() if d.metadata["title"] == "Remote")
    assert index.read([remote]) == rows[3:]
    with pytest.raises(ValueError, match="Unknown section"):
        index.read([str(uuid.uuid4())])
    revised = [dict(row, source_id=str(uuid.uuid4())) for row in rows]
    other = SectionIndex({**snapshot, "matches": revised})
    assert not (other.sections.keys() & index.sections.keys())


@pytest.mark.asyncio
async def test_unstructured_document_is_not_cut_and_partial_document_is_not_marked_complete():
    doc = str(uuid.uuid4())
    rows = [{"source_id": str(uuid.uuid4()), "document_id": doc, "source": "form.docx",
             "sequence": i, "text": str(i), "headings": [], "total_chunks": 3}
            for i in range(2)]
    index = SectionIndex({
        "matches": rows, "parent_reads": [],
        "query_results": [{"query": "Form", "source_ids": [rows[1]["source_id"]]}],
    })
    result = await index.retrieve("Form")
    assert result[0].metadata["sources"] == rows
    assert not result[0].metadata["complete"]


@pytest.mark.asyncio
async def test_full_procedure_preserves_distant_duties_without_adding_unmatched_documents():
    doc, other = str(uuid.uuid4()), str(uuid.uuid4())
    rows = [{"source_id": str(uuid.uuid4()), "document_id": doc, "source": "policy.docx",
             "sequence": i, "text": text, "headings": [heading], "total_chunks": 3}
            for i, (text, heading) in enumerate([
                ("Apply for access", "Application"), ("Register account", "Accounts"),
                ("Receive instruction before work", "Work"),
            ])]
    unrelated = {"source_id": str(uuid.uuid4()), "document_id": other,
                 "source": "other.docx", "text": "Other procedure", "sequence": 0,
                 "total_chunks": 1}
    index = SectionIndex({
        "matches": [*rows, unrelated],
        "parent_reads": [{"document_id": doc, "complete": True},
                         {"document_id": other, "complete": True}],
        "query_results": [{"query": "Access", "source_ids": [rows[0]["source_id"]]}],
    })
    sections = await index.retrieve("Access")
    assert sections[0].metadata["sources"] == rows[:1]
    parents = await index.retrieve("Access", whole_documents=True)
    assert len(parents) == 1
    assert parents[0].metadata["sources"] == rows
    assert parents[0].metadata["complete"]
