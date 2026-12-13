"""Identity and evidence preservation at the framework model-input boundary."""
import copy
import json

from langchain_core.messages import ToolMessage

from goavisa.source_context import deduplicate_evidence, project_tool_messages


def test_search_label_and_exact_reader_share_text_without_altering_original_receipts():
    body = "Перед передачею перевірити стан. Після передачі вести облік."
    source = "Обладнання/Порядок.docx"
    exact = {"source_id": "revision-one-chunk", "source": source, "text": body}
    search = {**exact, "text": source + "\n" + body}
    changed = {**exact, "text": body.replace("Після", "До")}
    receipts = [
        ToolMessage(content=json.dumps([exact]), name="read_document", tool_call_id="read"),
        ToolMessage(content=json.dumps({"matches": [search]}),
                    name="search_documents", tool_call_id="search"),
        ToolMessage(content=json.dumps([changed, exact]),
                    name="read_document", tool_call_id="conflict"),
    ]
    original = [m.model_dump() for m in receipts]
    projected = project_tool_messages(receipts, [search])
    read, found, conflict = [json.loads(m.content) for m in projected]
    assert read == [{"source_id": exact["source_id"], "source": source,
                     "text_reference": exact["source_id"]}]
    assert found["retrieval_progress"] == {"new_excerpts": 0, "reused_excerpts": 1}
    assert "text" not in found["matches"][0]
    # A changed clause under a conflicting ID is never silently substituted.
    assert conflict == [changed, exact]
    assert [m.model_dump() for m in receipts] == original


def test_separate_revision_and_table_result_survive_source_deduplication():
    old = {"source_id": "old", "source": "Policy", "text": "Keep records."}
    new = {**old, "source_id": "new"}
    value = [old, new, {"source_id": "old", "result": {"total": 14}}, old]
    before = copy.deepcopy(value)
    projected = deduplicate_evidence(value)
    assert projected[:3] == value[:3]
    assert projected[3]["text_reference"] == "old"
    assert value == before
    # An independent grader call gets a complete original again.
    assert deduplicate_evidence([old])[0] == old


def test_search_progress_counts_new_evidence_without_suppressing_search_results():
    old = {"source_id": "known", "source": "A", "text": "Existing rule"}
    new = {"source_id": "additional", "source": "B", "text": "Additional condition"}
    receipt = ToolMessage(content=json.dumps({"matches": [old, new], "scope": "corpus"}),
                          name="search_documents", tool_call_id="search")
    data = json.loads(project_tool_messages([receipt], [old])[0].content)
    assert data["retrieval_progress"] == {"new_excerpts": 1, "reused_excerpts": 1}
    assert data["matches"][1] == new
    assert data["scope"] == "corpus"
