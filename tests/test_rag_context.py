"""Framework invariants; answer quality is separately checked through the live HTTP API."""

import json
import uuid

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import PrivateAttr
from test_chat_contract import ReplyModel, client_for, model_reply, payload

from goavisa.agent import UserContext, build_agent
from goavisa.models import model_for
from goavisa.rag_context import DocumentContextMiddleware
from goavisa.settings import get_settings


class BindingModel(ReplyModel):
    _bindings: list[dict] = PrivateAttr(default_factory=list)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        self._bindings.append(kwargs)
        return self


@pytest.mark.asyncio
@pytest.mark.parametrize("content_kind", ["instruction", "answer"])
@pytest.mark.parametrize("repairs,accept_final", [(1, True), (2, True), (2, False)])
async def test_compound_request_reads_each_subject_before_writing_and_reuses_on_repair(
    content_kind, repairs, accept_final,
):
    publication, rid, cid = (str(uuid.uuid4()) for _ in range(3))
    subjects = {name: str(uuid.uuid4()) for name in ("equipment", "network", "software")}
    source_ids = {doc: str(uuid.uuid4()) for doc in subjects.values()}
    unrelated_doc, unrelated_source = str(uuid.uuid4()), str(uuid.uuid4())
    searches, reads, classifications, reviews = [], [], [], []
    catalogs = []

    async def classify(value):
        assert searches == ["All three subjects"]
        assert json.loads(value["workspace_evidence"])[0]["text"] == "Other"
        classifications.append(value)
        return {
            "scope": "document", "needs_full_document": True,
            "content_kind": content_kind,
            "task": "All three subjects",
            "search_query": "all subjects",
            "search_queries": list(subjects),
        }

    async def lookup(query):
        searches.append(query)
        extra = {"document_id": unrelated_doc, "source_id": unrelated_source, "text": "Other"}
        if query not in subjects:
            return [extra]
        doc = subjects[query]
        return [{"document_id": doc, "source_id": source_ids[doc], "text": query}, extra]

    async def read(value):
        doc = value["document_id"]
        reads.append(doc)
        return [{
            "document_id": doc, "source_id": str(uuid.uuid5(uuid.UUID(doc), "start")),
            "text": f"Complete {doc}", "sequence": 0, "total_chunks": 2,
        }, {
            "document_id": doc, "source_id": source_ids[doc], "text": f"Complete {doc}",
            "sequence": 1, "total_chunks": 2,
        }]

    async def catalog(value):
        catalogs.append(value)
        return [{"document_id": doc, "source": f"{name}.docx", "chunks": 1}
                for name, doc in subjects.items()]

    async def review(**kwargs):
        reviews.append(kwargs)
        shared_task = json.loads(kwargs["inputs"])["resolved_task"]
        assert shared_task["task"] == "All three subjects"
        assert shared_task["search_queries"] == list(subjects)
        for doc in subjects.values():
            assert f"Complete {doc}" in kwargs["context"]
        return {"score": accept_final and len(reviews) == repairs + 1, "comment": "Repair"}

    settings = get_settings()
    model = BindingModel(responses=[*[model_reply("Draft") for _ in range(repairs)],
                                    model_reply("Final")])
    agent = build_agent(
        settings, checkpointer=InMemorySaver(), model=model,
        review_evaluator=review,
        retrieval_middleware=DocumentContextMiddleware(
            FakeListChatModel(responses=["Unused"]), lookup, publication,
            RunnableLambda(classify), RunnableLambda(read),
            catalog_reader=RunnableLambda(catalog),
        ),
    )
    result = await agent.ainvoke(
        {"request_id": rid, "messages": [HumanMessage(id=rid, content="All three subjects")]},
        {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid, publication),
    )
    assert result["structured_response"].answer == "Final"
    assert set(reads) == set(subjects.values()) and len(reads) == 3
    for doc in subjects.values():
        assert [row["sequence"] for row in result["retrieval"]["matches"]
                if row["document_id"] == doc] == [0, 1]
    assert set(searches) == {"All three subjects", *subjects} and len(searches) == 4
    assert len(classifications) == 1 and len(reviews) == repairs + 1
    assert result["answer_review"]["score"] is accept_final
    assert "planner_usage" not in result["retrieval"]
    assert catalogs == [{"name": ""}]
    assert len(result["retrieval"]["catalog_window"]) == 3
    assert len(result["retrieval"]["query_results"]) == 3
    # Inspect the SDK payload without sending it: a legacy max_tokens override can
    # be overwritten by the model's default max_completion_tokens in Responses.
    assert all(b["max_completion_tokens"] == settings.compound_instruction_max_output_tokens
               for b in model._bindings)
    payload = model_for(settings)._get_request_payload(
        [HumanMessage(content="Never sent")],
        max_completion_tokens=model._bindings[-1]["max_completion_tokens"],
    )
    assert payload["max_output_tokens"] == settings.compound_instruction_max_output_tokens


@pytest.mark.asyncio
async def test_scope_uses_user_history_before_draft_and_cannot_be_bypassed_by_general_review():
    source, rid, cid = (str(uuid.uuid4()) for _ in range(3))
    classifications, evaluations = [], []

    async def classify(value):
        classifications.append(value)
        assert json.loads(value["user_history"]) == ["How do I get a workspace token?"]
        return {"scope": "document", "reasoning": "The user asked about workspace access."}

    async def lookup(query):
        return [{"source_id": source, "text": "A workspace token is an access credential."}]

    async def evaluate(**kwargs):
        evaluations.append(kwargs)
        scope = "general" if len(evaluations) == 1 else "document"
        return {"score": True, "comment": "", "checks": {
            "grounding": {"assessment": {"scope": scope}}
        }}

    agent = build_agent(
        get_settings(), checkpointer=InMemorySaver(),
        model=ReplyModel(responses=[model_reply("A souvenir."), model_reply("Access credential.")]),
        review_evaluator=evaluate,
        retrieval_middleware=DocumentContextMiddleware(
            FakeListChatModel(responses=["token"]), lookup, None, RunnableLambda(classify)
        ),
    )
    result = await agent.ainvoke(
        {"request_id": rid, "messages": [
            HumanMessage(content="A generated summary repeats an earlier souvenir guess.",
                         additional_kwargs={"lc_source": "summarization"}),
            HumanMessage(content="How do I get a workspace token?"),
            model_reply("A token means a souvenir."),
            HumanMessage(content="token", id=rid),
        ]},
        {"configurable": {"thread_id": cid}}, context=UserContext("test", cid),
    )
    assert len(classifications) == 1
    assert result["answer_review"]["attempts"] == 2
    assert result["structured_response"].answer == "Access credential."


@pytest.mark.asyncio
async def test_initial_evidence_cannot_be_bypassed_by_a_direct_uncited_answer():
    requests, reviews = [], []
    publication, source, cid = (str(uuid.uuid4()) for _ in range(3))

    async def lookup(query):
        requests.append(query)
        return [{"source_id": source, "text": "The policy requires a memo."}]

    async def review(**kwargs):
        reviews.append(kwargs)
        assert source in kwargs["context"]
        return {"score": len(reviews) != 1, "comment": "Use the supplied policy."}

    settings = get_settings().model_copy(update={"answer_review_enabled": True})
    agent = build_agent(
        settings,
        checkpointer=InMemorySaver(),
        model=ReplyModel(responses=[model_reply("Guess"), model_reply("Memo"), model_reply("Hi")]),
        review_evaluator=review,
        retrieval_middleware=DocumentContextMiddleware(
            FakeListChatModel(responses=["new topic"]), lookup, publication
        ),
    )
    config = {"configurable": {"thread_id": cid}}
    context = UserContext("owner", cid, publication)
    rid = str(uuid.uuid4())
    result = await agent.ainvoke(
        {"request_id": rid, "messages": [HumanMessage(content="policy", id=rid)]},
        config,
        context=context,
    )
    assert result["structured_response"].answer == "Memo"
    assert result["seen_sources"][source] == rid
    assert result["answer_review"]["attempts"] == 2
    assert requests == ["policy"]  # Revision never repeats initial retrieval.
    assert len(reviews) == 2  # Neither draft called a search tool or supplied citations.

    new_id = str(uuid.uuid4())
    result = await agent.ainvoke(
        {"request_id": new_id, "messages": [HumanMessage(content="hello", id=new_id)]},
        config,
        context=context,
    )
    assert requests == ["policy", "hello", "new topic"]
    assert result["retrieval"]["original_query"] == "hello"
    assert result["retrieval"]["request_id"] == new_id
    assert result["seen_sources"][source] == new_id
    assert result["answer_review"]["attempts"] == 1


def test_retrieval_failure_retries_once_and_preserves_accepted_question():
    owner = uuid.uuid4()
    calls = []
    model = ReplyModel(responses=[model_reply("Must never run"), model_reply("unused")])

    async def unavailable(query):
        calls.append(query)
        raise httpx.ReadError("controlled retrieval failure")

    with client_for(owner, model) as client:

        async def agent_for(publication):
            # Use the no-publication context and force lookup to fail before the model.
            class UnavailableContext(DocumentContextMiddleware):
                async def abefore_agent(self, state, runtime):
                    from goavisa.rag_context import RetrievalUnavailable

                    try:
                        await self.lookup.ainvoke("accepted")
                    except httpx.ReadError as error:
                        raise RetrievalUnavailable("controlled") from error

            return build_agent(
                get_settings(),
                checkpointer=client.app.state.saver,
                model=model,
                retrieval_middleware=UnavailableContext(model, unavailable, None),
            )

        client.app.state.agent_for = agent_for
        request = payload("accepted question")
        response = client.post("/api/v1/chat", json=request)
        assert response.status_code == 503
        assert response.json()["detail"] == "retrieval_unavailable"
        assert len(calls) == 2 and model.i == 0
        cid = uuid.uuid5(owner, request["request_id"])
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert [(m["role"], m["content"]) for m in history] == [("user", "accepted question")]
        client.delete(f"/api/v1/admin/conversations/{cid}")


def test_all_local_model_roles_use_ollama_without_openai_options():
    settings = get_settings().model_copy(
        update={
            "model_provider": "ollama", "openai_model": "local-tool-model",
            "query_model": None, "review_model": None, "memory_model": None, "summary_model": None,
        }
    )
    for role in ("agent", "query", "review", "memory", "summary"):
        model = model_for(settings, role)
        assert type(model).__name__ == "ChatOllama"
        assert model.model == "local-tool-model"
        assert not hasattr(model, "use_responses_api")


@pytest.mark.asyncio
async def test_framework_repairs_citation_format_before_api_commit():
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    model = ReplyModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "AgentReply", "id": "bad-format",
            "args": {"answer": f"Claim [{first}; {second}]", "source_ids": [first, second]},
        }]),
        AIMessage(content="", tool_calls=[{
            "name": "AgentReply", "id": "corrected-format",
            "args": {"answer": f"Claim [{first}] [{second}]", "source_ids": [first, second]},
        }]),
    ])
    async def evaluate(**kwargs):
        return {"score": True, "comment": "Supported."}

    agent = build_agent(
        get_settings(), checkpointer=InMemorySaver(), model=model, review_evaluator=evaluate
    )
    rid = str(uuid.uuid4())
    result = await agent.ainvoke(
        {
            "request_id": rid, "messages": [HumanMessage(content="claim", id=rid)],
            "seen_sources": {first: rid, second: rid},
            "retrieval": {"request_id": rid, "matches": []},
        },
        {"configurable": {"thread_id": str(uuid.uuid4())}},
        context=UserContext("test", "test"),
    )
    assert result["structured_response"].source_ids == [first, second]
    assert result["structured_response"].answer == f"Claim [{first}] [{second}]"
    assert any(m.type == "tool" and "source_ids must exactly match" in m.content
               for m in result["messages"])
