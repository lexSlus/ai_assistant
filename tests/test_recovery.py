"""Crash boundaries and concurrent API instances over real durable framework state."""

import hashlib
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import PrivateAttr
from test_chat_contract import ReplyModel, client_for, model_reply, payload

from goavisa.agent import UserContext
from goavisa.schemas import ChatRequest
from goavisa.settings import get_settings


class PausedModel(ReplyModel):
    _entered: threading.Event = PrivateAttr(default_factory=threading.Event)
    _release: threading.Event = PrivateAttr(default_factory=threading.Event)

    def _generate(self, *args, **kwargs):
        self._entered.set()
        assert self._release.wait(15)
        return super()._generate(*args, **kwargs)


def test_two_instances_serialize_same_conversation():
    owner = uuid.uuid4()
    first_model = PausedModel(responses=[model_reply("One"), model_reply("Unused")])
    second_model = ReplyModel(responses=[model_reply("Should not run")])
    request = payload()
    with client_for(owner, first_model) as first, client_for(owner, second_model) as second:
        with ThreadPoolExecutor() as executor:
            running = executor.submit(first.post, "/api/v1/chat", json=request)
            assert first_model._entered.wait(15)
            try:
                duplicate = second.post("/api/v1/chat", json=request)
                assert duplicate.status_code == 409
                cid = str(uuid.uuid5(owner, request["request_id"]))
                competing = second.post("/api/v1/chat", json=payload("next", cid, 1002))
                assert competing.status_code == 409
                assert second.delete(f"/api/v1/admin/conversations/{cid}").status_code == 409
            finally:
                first_model._release.set()
            result = running.result(timeout=15)
            assert result.status_code == 200, result.text
            assert second.post("/api/v1/chat", json=request).json() == result.json()
            assert len(second.get(f"/api/v1/chat/conversations/{cid}/messages").json()) == 2
        assert second.delete(f"/api/v1/admin/conversations/{cid}").status_code == 200


def seed_running(owner, request):
    normalized = ChatRequest.model_validate(request)
    cid = uuid.uuid5(owner, request["request_id"])
    digest = hashlib.sha256(
        json.dumps(normalized.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()
    with psycopg.connect(get_settings().database_url.get_secret_value()) as conn:
        conn.execute(
            "INSERT INTO app_conversations(id,user_id,title,last_sequence) VALUES(%s,%s,%s,%s)",
            (cid, owner, "Recovery test", request["client_turn_sequence"]),
        )
        conn.execute(
            "INSERT INTO app_requests(user_id,request_id,conversation_id,"
            "payload_hash,sequence,status) "
            "VALUES(%s,%s,%s,%s,%s,'running')",
            (owner, normalized.request_id, cid, digest, normalized.client_turn_sequence),
        )
    return cid


def test_restore_after_final_checkpoint_before_http_commit():
    owner = uuid.uuid4()
    request = payload()
    cid = seed_running(owner, request)
    model = ReplyModel(responses=[model_reply("Recovered"), model_reply("Wrong regeneration")])
    with client_for(owner, model) as first:

        async def seed():
            agent = await first.app.state.agent_for(None)
            await agent.ainvoke(
                {
                    "messages": [HumanMessage(content=request["query"])],
                    "request_id": request["request_id"],
                },
                {"configurable": {"thread_id": str(cid)}},
                context=UserContext(str(owner), str(cid)),
            )

        first.portal.call(seed)
    with client_for(owner, model) as restarted:
        response = restarted.post("/api/v1/chat", json=request)
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == "Recovered"
        assert model.i == 1
        assert len(restarted.get(f"/api/v1/chat/conversations/{cid}/messages").json()) == 2
        restarted.delete(f"/api/v1/admin/conversations/{cid}")


def test_restore_with_pending_framework_tool():
    owner = uuid.uuid4()
    request = payload("Read saved preferences")
    cid = seed_running(owner, request)
    model = ReplyModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "recall_preferences",
                        "args": {},
                        "id": "call_pending",
                    }
                ],
            ),
            model_reply("No saved preferences"),
            model_reply("Unexpected"),
        ]
    )
    with client_for(owner, model) as first:

        async def seed():
            agent = await first.app.state.agent_for(None)
            await agent.ainvoke(
                {
                    "messages": [HumanMessage(content=request["query"])],
                    "request_id": request["request_id"],
                },
                {"configurable": {"thread_id": str(cid)}},
                context=UserContext(str(owner), str(cid)),
                interrupt_before=["tools"],
            )
            assert (await agent.aget_state({"configurable": {"thread_id": str(cid)}})).next

        first.portal.call(seed)
    with client_for(owner, model) as restarted:
        response = restarted.post("/api/v1/chat", json=request)
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == "No saved preferences"
        assert model.i == 2
        assert restarted.post("/api/v1/chat", json=request).json() == response.json()
        restarted.delete(f"/api/v1/admin/conversations/{cid}")


def test_budget_includes_tool_loading_and_does_not_publish_partial_turn():
    import asyncio

    owner = uuid.uuid4()
    model = ReplyModel(responses=[model_reply("Unused")])
    with client_for(owner, model) as client:
        client.app.state.settings.request_timeout = 0.02

        async def delayed_tools(publication):
            await asyncio.sleep(0.2)
            raise AssertionError("The request deadline should cancel this call")

        client.app.state.agent_for = delayed_tools
        request = payload()
        response = client.post("/api/v1/chat", json=request)
        assert response.status_code == 504
        assert response.json()["detail"] == "request_budget_exhausted"
        assert client.post("/api/v1/chat", json=request).status_code == 410
        cid = uuid.uuid5(owner, request["request_id"])
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert [(m["role"], m["content"]) for m in history] == [("user", request["query"])]
        client.delete(f"/api/v1/admin/conversations/{cid}")


@pytest.mark.parametrize("native_format", [False, True])
def test_reasoning_exhausting_output_budget_is_not_published_or_retried(native_format):
    owner = uuid.uuid4()
    model = ReplyModel(
        responses=[
            AIMessage(
                content=[],
                response_metadata={
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                },
            ),
            model_reply("Unexpected retry"),
        ]
    )
    with client_for(owner, model) as client:
        if native_format:
            from langchain.agents.structured_output import ProviderStrategy

            from goavisa.agent import build_agent
            from goavisa.schemas import AgentReply

            async def native_agent(publication):
                return build_agent(
                    client.app.state.settings, checkpointer=client.app.state.saver,
                    model=model, response_format=ProviderStrategy(AgentReply),
                )

            client.app.state.agent_for = native_agent
        request = payload()
        response = client.post("/api/v1/chat", json=request)
        assert response.status_code == 502, response.text
        assert response.json()["detail"] == "model_output_limit_exhausted"
        assert client.post("/api/v1/chat", json=request).status_code == 410
        assert model.i == 1
        cid = uuid.uuid5(owner, request["request_id"])
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert [(m["role"], m["content"]) for m in history] == [("user", request["query"])]
        client.delete(f"/api/v1/admin/conversations/{cid}")


def test_api_reserves_synthesis_and_reviewed_repair_after_six_tool_rounds():
    from langchain.tools import tool

    from goavisa.agent import build_agent
    from goavisa.rag_context import DocumentContextMiddleware

    class VisibleToolsModel(ReplyModel):
        _visible_tools: list[list[str]] = PrivateAttr(default_factory=list)

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            self._visible_tools.append([t.name for t in tools])
            return self

    @tool
    def read_step(index: int) -> str:
        """Read a controlled fixture step, without external calls."""
        return f"Step {index}"

    calls = [AIMessage(content="", tool_calls=[{
        "name": "read_step", "args": {"index": i}, "id": f"read-{i}",
    }]) for i in range(6)]
    model = VisibleToolsModel(responses=[*calls, model_reply("Draft"), model_reply("Final")])
    reviews = []

    async def evaluate(**kwargs):
        reviews.append(kwargs)
        return {"score": len(reviews) == 2, "comment": "Repair the first draft"}

    with client_for(uuid.uuid4(), model) as client:
        async def agent_for(publication):
            return build_agent(
                client.app.state.settings, model=model, tools=[read_step],
                checkpointer=client.app.state.saver, review_evaluator=evaluate,
                retrieval_middleware=DocumentContextMiddleware(model, lambda _: [], None),
            )

        client.app.state.agent_for = agent_for
        response = client.post("/api/v1/chat", json=payload("A complex fixture task"))
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == "Final" and len(reviews) == 2
        assert len(model._visible_tools) == 8
        assert all("read_step" in names for names in model._visible_tools[:6])
        assert all("read_step" not in names for names in model._visible_tools[6:])
        cid = response.json()["conversation_id"]
        assert len(client.get(f"/api/v1/chat/conversations/{cid}/messages").json()) == 2
        client.delete(f"/api/v1/admin/conversations/{cid}")
