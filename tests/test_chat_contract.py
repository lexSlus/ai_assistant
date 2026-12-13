"""Real FastAPI + LangGraph + PostgreSQL, substituting only model generations."""

import asyncio
import uuid

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from goavisa.api import create_app
from goavisa.settings import get_settings


class ReplyModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def model_reply(text):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "AgentReply",
                "args": {"answer": text, "source_ids": [], "status": "resolved"},
                "id": "call_" + uuid.uuid4().hex,
            }
        ],
    )


def client_for(owner, model):
    settings = get_settings().model_copy(update={"local_user_id": owner, "langfuse_enabled": False})
    return TestClient(
        create_app(settings, model=model),
        backend_options={"loop_factory": asyncio.SelectorEventLoop},
    )


def payload(query="hello", conversation_id=None, sequence=1001):
    return {
        "query": query,
        "conversation_id": conversation_id,
        "request_id": str(uuid.uuid4()),
        "client_turn_sequence": sequence,
    }


def test_retry_returns_identical_payload_once_and_rejects_changed_body():
    owner = uuid.uuid4()
    model = ReplyModel(responses=[model_reply("Hello"), model_reply("Unexpected second call")])
    with client_for(owner, model) as client:
        request = payload()
        first = client.post("/api/v1/chat", json=request)
        assert first.status_code == 200, first.text
        repeated = client.post("/api/v1/chat", json=request)
        assert repeated.json() == first.json()
        assert model.i == 1  # A second generation would advance/reset the fake model.
        assert first.json()["sources"] == []
        changed = client.post("/api/v1/chat", json={**request, "query": "different"})
        assert changed.status_code == 409
        conversation = first.json()["conversation_id"]
        history = client.get(f"/api/v1/chat/conversations/{conversation}/messages").json()
        assert [(m["role"], m["content"]) for m in history] == [
            ("user", "hello"),
            ("assistant", "Hello"),
        ]
        assert client.delete(f"/api/v1/admin/conversations/{conversation}").status_code == 200


def test_continuation_restore_sequence_and_owner_isolation():
    owner = uuid.uuid4()
    model = ReplyModel(responses=[model_reply("First"), model_reply("Second")])
    with client_for(owner, model) as client:
        first = client.post("/api/v1/chat", json=payload()).json()
        conversation = first["conversation_id"]
    # A new app and saver access the same persistent conversation.
    with client_for(owner, model) as client:
        second = client.post("/api/v1/chat", json=payload("continue", conversation, 7000))
        assert second.status_code == 200, second.text
        history = client.get(f"/api/v1/chat/conversations/{conversation}/messages").json()
        assert len(history) == 4
        stale = client.post("/api/v1/chat", json=payload("stale", conversation, 6999))
        assert stale.status_code == 410
    with client_for(uuid.uuid4(), model) as stranger:
        assert (
            stranger.get(f"/api/v1/chat/conversations/{conversation}/messages").status_code == 404
        )
        assert (
            stranger.post("/api/v1/chat", json=payload("steal", conversation, 8000)).status_code
            == 409
        )
        assert stranger.get("/api/v1/chat/conversations").json() == []
        assert stranger.delete(f"/api/v1/admin/conversations/{conversation}").status_code == 404
    with client_for(owner, model) as client:
        assert client.delete(f"/api/v1/admin/conversations/{conversation}").status_code == 200


def test_client_identity_is_rejected_and_input_is_validated():
    model = ReplyModel(responses=[model_reply("Unused")])
    with client_for(uuid.uuid4(), model) as client:
        assert client.post("/api/v1/chat", json=payload("   ")).status_code == 422
        assert (
            client.post(
                "/api/v1/chat", json={**payload(), "user_id": str(uuid.uuid4())}
            ).status_code
            == 400
        )
        assert client.get("/health").json()["engine"] == "langchain"


def test_framework_repairs_invalid_source_identifier_without_publishing_partial_answer():
    invalid = model_reply("Remembered preference.")
    invalid.tool_calls[0]["args"]["source_ids"] = ["chat-history"]
    model = ReplyModel(
        responses=[invalid, model_reply("Remembered preference."), model_reply("Unused")]
    )
    with client_for(uuid.uuid4(), model) as client:
        response = client.post("/api/v1/chat", json=payload("Recall my preference."))
        assert response.status_code == 200, response.text
        assert model.i == 2  # LangChain ToolStrategy handles Pydantic validation feedback.
        assert response.json()["citations"] == []
        cid = response.json()["conversation_id"]
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert len(history) == 2
        client.delete(f"/api/v1/admin/conversations/{cid}")
