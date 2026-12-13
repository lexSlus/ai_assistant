"""Real framework routing/checkpoints; substitute the model and semantic evaluator."""

import uuid

from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from test_chat_contract import ReplyModel, client_for, model_reply, payload

from goavisa.agent import UserContext, build_agent
from goavisa.settings import get_settings

SOURCE = str(uuid.uuid4())


@tool
def read_document():
    """Read the test policy."""
    return {"source_id": SOURCE, "text": "Submit a memo. No approval is specified."}


def read_call():
    return AIMessage(
        content="",
        tool_calls=[{"name": "read_document", "args": {}, "id": "call_" + uuid.uuid4().hex}],
    )


def test_review_repair_resumes_from_checkpoint_and_resets_on_next_request():
    owner, cid = uuid.uuid4(), str(uuid.uuid4())
    model = ReplyModel(
        responses=[
            read_call(),
            model_reply("Get approval."),
            model_reply("Submit a memo."),
            read_call(),
            model_reply("Submit a memo."),
            model_reply("Hello."),
        ]
    )
    reviews = []

    async def evaluate(**kwargs):
        reviews.append(kwargs)
        return {"score": len(reviews) != 1, "comment": "Remove invented approval."}

    with client_for(owner, model) as client:

        async def run():
            def make():
                return build_agent(
                    get_settings().model_copy(update={"answer_review_enabled": True}),
                    checkpointer=client.app.state.saver,
                    tools=[read_document],
                    model=model,
                    review_evaluator=evaluate,
                )

            config = {"configurable": {"thread_id": cid}}
            context = UserContext(str(owner), cid)
            rid = str(uuid.uuid4())
            first = make()
            await first.ainvoke(
                {"request_id": rid, "messages": [HumanMessage(content="Procedure?", id=rid)]},
                config,
                context=context,
                interrupt_after=["SourceReviewMiddleware.after_agent"],
            )
            saved = await first.aget_state(config)
            assert saved.next and saved.values["structured_response"] is None
            assert len(reviews) == 1
            restarted = make()
            result = await restarted.ainvoke(None, config, context=context)
            assert result["structured_response"].answer == "Submit a memo."
            assert result["answer_review"]["attempts"] == 2
            assert result["answer_review"]["score"] is True
            assert len(reviews) == 2
            rid2 = str(uuid.uuid4())
            next_result = await restarted.ainvoke(
                {"request_id": rid2, "messages": [HumanMessage(content="Again?", id=rid2)]},
                config,
                context=context,
            )
            assert next_result["answer_review"]["attempts"] == 1
            assert len(reviews) == 3
            rid3 = str(uuid.uuid4())
            await restarted.ainvoke(
                {"request_id": rid3, "messages": [HumanMessage(content="Hi", id=rid3)]},
                config,
                context=context,
            )
            assert len(reviews) == 3  # Ordinary conversation has no paid review.
            await client.app.state.saver.adelete_thread(cid)

        client.portal.call(run)


def test_second_rejection_stops_and_never_publishes_unchecked_answer():
    owner = uuid.uuid4()
    model = ReplyModel(responses=[read_call(), model_reply("Wrong."), model_reply("Still wrong.")])
    reviews = []

    async def reject(**kwargs):
        reviews.append(kwargs)
        return {"score": False, "comment": "Unsupported approval."}

    with client_for(owner, model) as client:

        async def agent_for(publication):
            return build_agent(
                get_settings().model_copy(update={"answer_review_enabled": True}),
                checkpointer=client.app.state.saver,
                tools=[read_document],
                model=model,
                review_evaluator=reject,
            )

        client.app.state.agent_for = agent_for
        request = payload("Procedure?")
        response = client.post("/api/v1/chat", json=request)
        assert response.status_code == 502, response.text
        assert response.json()["detail"] == "answer_verification_failed"
        assert len(reviews) == 2
        assert client.post("/api/v1/chat", json=request).status_code == 410
        assert len(reviews) == 2
        cid = uuid.uuid5(owner, request["request_id"])
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert [(m["role"], m["content"]) for m in history] == [("user", request["query"])]
        client.delete(f"/api/v1/admin/conversations/{cid}")
