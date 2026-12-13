import json

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableCell, TableData
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
from test_chat_contract import ReplyModel

from goavisa.procedure_catalog import ProcedureCatalog
from goavisa.procedure_preparation import preparation_schema, prepared_part_graph
from goavisa.procedure_review import expand_line_audit, line_audit_schema, procedure_evaluator


def original(path, text, *, table=False):
    doc = DoclingDocument(name=path)
    for line in text.split("\n"):
        doc.add_text(label=DocItemLabel.TEXT, text=line)
    if table:
        doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[TableCell(
            text="17", start_row_offset_idx=0, end_row_offset_idx=1,
            start_col_offset_idx=0, end_col_offset_idx=1,
        )]))
    return {"source": path, "docling_json": doc.model_dump(mode="json")}


def source(path, text):
    return {"source": path, "text": text, "source_id": path + ":0", "document_id": path,
            "sequence": 0, "total_chunks": 1}


def test_reference_candidates_keep_owning_family_and_explicit_ambiguity():
    rows = [original("travel/policy.docx", "Before entry submit Appendix 3."),
            original("travel/form.docx", "Appendix 3\nto the travel policy"),
            original("training/form.docx", "Appendix 3\nto the training policy"),
            original("travel/other.docx", "Appendix 3\nto a different policy")]
    catalog = ProcedureCatalog(rows)
    links = catalog.reference_links([source(rows[0]["source"], "Before entry submit Appendix 3.")],
                                    list(catalog.documents))
    assert links[0]["candidates"] == ["travel/form.docx", "travel/other.docx"]
    assert links[0]["line"] == 0
    assert not catalog.reference_links([source("travel/form.docx", "Appendix 3")],
                                       list(catalog.documents))
    schema = preparation_schema([], links)
    with pytest.raises(ValidationError):
        schema.model_validate({"document_paths": []})


@pytest.mark.asyncio
@pytest.mark.parametrize("need_counts", [False, True])
async def test_dependent_form_is_read_while_unneeded_inventory_can_be_deferred(need_counts):
    policy = source("travel/policy.docx", "Before entry submit Appendix 3.\nAfter return register.")
    inventory = source("travel/inventory.docx", "Vehicles\n17")
    form = source("travel/entry.docx", "Appendix 3\nApplicant, date, executor phone.")
    catalog = ProcedureCatalog([original(policy["source"], policy["text"]),
                                original(inventory["source"], "Vehicles", table=True),
                                original(form["source"], form["text"], table=True)])
    assert not catalog.can_defer_table(form["source"])
    decision = {"document_paths": [],
                "reference_0": {"action": "read", "reason": "Entry prerequisite"},
                "table_0": {"action": "keep" if need_counts else "defer_reference_data",
                            "reason": "" if need_counts else "No quantity-dependent decision"}}
    model = ReplyModel(profile={"structured_output": True},
                       responses=[AIMessage(content=json.dumps(decision)),
                                  AIMessage(content="Unexpected additional model call")])
    calls = []

    async def read(value):
        assert value == {"document_paths": [form["source"]]}
        calls.append("read")
        return [form]

    async def answer(state):
        calls.append("answer")
        assert state["sources"] == ([policy, inventory, form] if need_counts else [policy, form])
        link = state["task_contract"]["original_reference_links"][0]
        assert link["source_id"] == policy["source_id"]
        assert link["loaded_candidates"] == [form["source"]]
        assert link["selection_note"]["reason"] == "Entry prerequisite"
        return {"draft": {"blocks": []}}

    graph = prepared_part_graph(model, RunnableLambda(read), RunnableLambda(answer), catalog)
    await graph.ainvoke({
        "question": "Arrange travel", "sources": [policy, inventory],
        "available_files": list(catalog.documents),
    })
    assert calls == ["read", "answer"] and model.i == 1


@pytest.mark.asyncio
async def test_new_parent_reference_is_loaded_without_another_selection_call():
    initial = source("travel/start.docx", "The registration policy also applies.")
    parent = source("travel/policy.docx", "Before entry submit Appendix 3.")
    form = source("travel/form.docx", "Appendix 3\nName and date.")
    catalog = ProcedureCatalog([original(r["source"], r["text"]) for r in [initial, parent, form]])
    model = ReplyModel(profile={"structured_output": True}, responses=[AIMessage(
        content=json.dumps({"document_paths": [parent["source"]]})),
        AIMessage(content="Unexpected additional model call")])
    calls = []

    async def read(value):
        calls.append(value["document_paths"])
        return [r for r in [parent, form] if r["source"] in value["document_paths"]]

    result = await prepared_part_graph(model, RunnableLambda(read), RunnableLambda(lambda s: s),
                                       catalog).ainvoke({"question": "Complete registration",
        "sources": [initial], "available_files": list(catalog.documents)})
    assert calls == [[parent["source"]], [form["source"]]] and model.i == 1
    assert result["sources"] == [initial, parent, form]


def test_line_audit_requires_every_nonempty_line_and_existing_block():
    rows = [source("policy.docx", "Before entry sign.\n\nAfter return register.")]
    blocks = [{"text": "Sign before entry.", "source_ids": [rows[0]["source_id"]]}]
    schema, slots = line_audit_schema(rows, blocks)
    for values in ([0], [0, 99], [0, -3], [0, -1], [0, {"basis": "operative_rule"}]):
        with pytest.raises(ValidationError):
            schema.model_validate({"coverage": {"source_0": values}, "issues": []})
    a = schema.model_validate({"coverage": {"source_0": [0, {
        "basis": "operative_rule", "detail": "Register after return."}]},
        "issues": []}).model_dump()
    expanded = expand_line_audit(a, slots, rows, blocks)
    missing = expanded["coverage"]["source_0"]["requirements"][1]
    assert missing["evidence_lines"] == [2]
    assert missing["missing_detail"] == "Register after return."


@pytest.mark.asyncio
async def test_compact_review_reports_missing_completion_and_checks_literal_citations(monkeypatch):
    rows = [source("policy.docx", "Sign before entry.\nAfter return register."),
            source("other.docx", "An unrelated condition.")]
    blocks = [{"text": "Sign before entry.", "source_ids": [rows[1]["source_id"]]}]

    def make_judge(**options):
        async def judge(**payload):
            context = json.loads(payload["context"])
            assert [s["audit_slot"] for s in context["sources"]] == ["source_0", "source_1"]
            return {"coverage": {"source_0": [0, {
                "basis": "operative_rule", "detail": "Register after return."}],
                "source_1": [-2]}, "issues": []}
        return judge

    monkeypatch.setattr("goavisa.procedure_review.create_async_llm_as_judge", make_judge)
    result = await procedure_evaluator(None, compact=True)(
        inputs=json.dumps({"resolved_task": {"task": "Travel"}, "answer_blocks": blocks}),
        outputs="{}", context=json.dumps({"sources": rows}),
    )
    assert not result["score"]
    issues = result["checks"]["procedure_audit"]["issues"]
    assert any(i["explanation"] == "Register after return." for i in issues)
    assert any("Cite supporting excerpt" in i["explanation"] for i in issues)


@pytest.mark.asyncio
async def test_compact_review_reuses_unchanged_accepted_window(monkeypatch):
    rows = [source("first.docx", "A" * 32001), source("second.docx", "B")]
    blocks = [{"text": "A", "source_ids": [rows[0]["source_id"]]},
              {"text": "B", "source_ids": [rows[1]["source_id"]]}]
    calls = []

    def make_judge(**options):
        async def judge(**payload):
            slots = json.loads(payload["context"])["audit_slots"]
            sid = slots["source_0"]["source_id"]
            calls.append(sid)
            return {"coverage": {"source_0": [0 if sid == rows[0]["source_id"] else 1]},
                    "issues": []}
        return judge

    monkeypatch.setattr("goavisa.procedure_review.create_async_llm_as_judge", make_judge)
    judge = procedure_evaluator(None, compact=True)
    value = {"inputs": json.dumps({"resolved_task": {"task": "Both"}, "answer_blocks": blocks}),
             "outputs": "{}", "context": json.dumps({"sources": rows})}
    prior = await judge(**value)
    assert prior["score"]
    calls.clear()
    blocks[0]["text"] = "Corrected A"
    await judge(**{**value, "inputs": json.dumps({"resolved_task": {"task": "Both"},
                                                  "answer_blocks": blocks})},
                previous_review=prior, changed_block_indices=[0])
    assert calls == [rows[0]["source_id"]]
