import json
import uuid

import pytest
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from test_summarization import CaptureModel

from goavisa.agent import UserContext, build_agent
from goavisa.rag_context import DocumentContextMiddleware, dialogue_messages
from goavisa.schemas import CitedReply, StructuredReply, plain_reply
from goavisa.settings import get_settings


@pytest.mark.asyncio
async def test_accepted_offer_is_fixed_before_draft_and_future_offer_cannot_change_it():
    rid, cid, source = (str(uuid.uuid4()) for _ in range(3))
    task = {
        "scope": "document",
        "task": "Make the offered table of two decisions",
        "output_format": "table",
        "search_query": "two decisions",
        "reference_message_id": "delivered-offer",
        "requirements": ["two rows"],
    }
    inputs = []

    async def classify(value):
        history = json.loads(value["conversation"])
        assert history[-1]["id"] == "delivered-offer"
        assert "Make a table?" in history[-1]["content"]
        assert "NEW future offer" not in value["conversation"]
        return task

    async def lookup(query):
        return [{"source_id": source, "text": "Two source decisions"}]

    async def evaluate(**kwargs):
        inputs.append(kwargs)
        assert json.loads(kwargs["inputs"])["resolved_task"] == task
        assert "NEW future offer" not in kwargs["outputs"]
        return {"score": True, "comment": ""}

    raw = {
        "blocks": [{"text": "| Decision |\n|---|\n| A |\n| B |", "source_ids": [source]}],
        "follow_up": "NEW future offer: also make a list of all laws?",
    }
    model = CaptureModel(responses=[AIMessage(content=json.dumps(raw))])
    agent = build_agent(
        get_settings(),
        checkpointer=InMemorySaver(),
        model=model,
        response_format=ProviderStrategy(StructuredReply),
        review_evaluator=evaluate,
        retrieval_middleware=DocumentContextMiddleware(
            FakeListChatModel(responses=["unused"]), lookup, "publication", RunnableLambda(classify)
        ),
    )
    result = await agent.ainvoke(
        {
            "request_id": rid,
            "messages": [
                HumanMessage(content="Which decisions?"),
                AIMessage(id="delivered-offer", content=json.dumps({"answer": "Make a table?"})),
                HumanMessage(content="Yes", id=rid),
            ],
        },
        {"configurable": {"thread_id": cid}},
        context=UserContext("owner", cid, "publication"),
    )
    answer = plain_reply(result["structured_response"])
    CitedReply.model_validate(answer.model_dump())
    assert answer.source_ids == [source]
    assert result["answer_review"]["attempts"] == 1
    assert dialogue_messages(result["messages"])[-1].content == answer.answer


def test_two_evidence_references_render_without_model_generated_punctuation():
    refs = [str(uuid.uuid4()), str(uuid.uuid4())]
    reply = plain_reply({"blocks": [{"text": "Supported claim.", "source_ids": refs}]})
    assert reply.answer == f"Supported claim.\n\n[{refs[0]}] [{refs[1]}]"
    CitedReply.model_validate(reply.model_dump())

    duplicated = plain_reply(
        {"blocks": [{"text": f"Supported claim. [{refs[0]}, {refs[1]}]", "source_ids": refs}]}
    )
    assert duplicated.answer == reply.answer
    undeclared = str(uuid.uuid4())
    with pytest.raises(ValueError):
        CitedReply.model_validate(
            plain_reply(
                {
                    "blocks": [
                        {
                            "text": f"Claim [{refs[0]}; {undeclared}]",
                            "source_ids": refs,
                        }
                    ]
                }
            ).model_dump()
        )


@pytest.mark.asyncio
async def test_procedure_parent_reads_continue_past_first_window():
    from types import SimpleNamespace

    rid, source = str(uuid.uuid4()), str(uuid.uuid4())
    pages = []

    async def lookup(query):
        return [{"source_id": source, "document_id": "parent", "text": "opening clause"}]

    async def read(args):
        start = args["start_sequence"]
        pages.append(start)
        return [
            {
                "source_id": source if n == 0 else str(uuid.uuid5(uuid.UUID(source), str(n))),
                "document_id": "parent",
                "sequence": n,
                "total_chunks": 8,
                "text": "final mandatory action" if n == 7 else "clause",
            }
            for n in range(start, min(start + 6, 8))
        ]

    middleware = DocumentContextMiddleware(
        FakeListChatModel(responses=["unused"]),
        lookup,
        "publication",
        RunnableLambda(lambda _: {"scope": "document", "needs_full_document": True}),
        RunnableLambda(read),
    )
    result = await middleware.abefore_agent(
        {"request_id": rid, "messages": [HumanMessage(content="how", id=rid)]},
        SimpleNamespace(context=SimpleNamespace(publication_id="publication")),
    )
    assert pages == [0, 6]
    assert len(result["retrieval"]["matches"]) == 8
    assert result["retrieval"]["matches"][-1]["text"] == "final mandatory action"
    assert result["retrieval"]["parent_reads"] == [{"document_id": "parent", "complete": True}]
