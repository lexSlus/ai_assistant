"""File bytes and HTTP ownership; semantic quality is exercised separately against the model."""

import io
import json
import uuid

import pytest
from docx import Document
from openpyxl import load_workbook
from test_chat_contract import ReplyModel, client_for, model_reply, payload

from goavisa.artifacts import export_answer


@pytest.mark.asyncio
async def test_ready_exporters_preserve_draft_table_and_literal_formula():
    markdown = (
        "# Чернетка\n\nКому: [посада]\n\n| Назва | Кількість |\n|---|---|\n| ПК | 0 |\n| =1+1 | |"
    )

    def call(format):
        return {
            "name": "export_answer",
            "type": "tool_call",
            "id": "export",
            "args": {"markdown": markdown, "format": format},
        }

    word = await export_answer.ainvoke(call("docx"))
    document = Document(io.BytesIO(word.artifact["content"]))
    assert any(p.text == "Чернетка" for p in document.paragraphs)
    assert any("[посада]" in p.text for p in document.paragraphs)
    assert document.tables[0].cell(1, 1).text == "0"
    excel = await export_answer.ainvoke(call("xlsx"))
    workbook = load_workbook(io.BytesIO(excel.artifact["content"]))
    sheet = workbook.active
    assert sheet.cell(2, 2).value == "0"
    assert sheet.cell(3, 1).value == "=1+1"
    assert sheet.cell(3, 1).data_type == "s"
    assert sheet.cell(3, 2).value is None


def test_stream_commit_retry_and_artifact_owner(monkeypatch):
    # Keep real FastAPI, PostgreSQL, LangGraph, SSE and object storage. Replace model only.
    from goavisa import turns

    original_invoke = turns.invoke_agent

    async def force_export(*args, **kwargs):
        result = await original_invoke(*args, **kwargs)
        result["retrieval"] = {"intent": {"output_format": "docx"}}
        return result

    monkeypatch.setattr(turns, "invoke_agent", force_export)
    owner = uuid.uuid4()
    model = ReplyModel(responses=[model_reply("Чернетка\n\nПрошу [заповнити].")])
    with client_for(owner, model) as client:
        body = payload()
        stream = client.post("/api/v1/chat", json=body, headers={"Accept": "text/event-stream"})
        assert stream.status_code == 200
        assert "text/event-stream" in stream.headers["content-type"]
        events = []
        for frame in stream.text.replace("\r\n", "\n").split("\n\n"):
            lines = frame.splitlines()
            kind = next((line[7:] for line in lines if line.startswith("event: ")), None)
            data = next((line[6:] for line in lines if line.startswith("data: ")), None)
            if kind and data:
                events.append((kind, json.loads(data)))
        assert events[0][0] == "progress"
        assert events[-1][0] == "result", events
        assert all("Чернетка" not in json.dumps(e[1], ensure_ascii=False) for e in events[:-1])
        result = events[-1][1]
        assert client.post("/api/v1/chat", json=body).json() == result
        url = result["answer"].split("](")[-1].rstrip(")")
        downloaded = client.get(url)
        assert downloaded.status_code == 200
        Document(io.BytesIO(downloaded.content))
        cid = result["conversation_id"]
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert history[-1]["content"] == result["answer"]
        with client_for(uuid.uuid4(), model) as stranger:
            assert stranger.get(url).status_code == 404
        assert client.delete(f"/api/v1/admin/conversations/{cid}").status_code == 200
        assert client.get(url).status_code == 404
