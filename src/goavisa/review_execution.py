"""A bounded LangGraph review stage; technical recovery never visits the author."""

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from openai import APIError
from pydantic import ValidationError
from typing_extensions import TypedDict

from goavisa.model_outcomes import ModelStageError, provider_outcome


class ReviewState(TypedDict):
    payload: dict
    recovery_allowed: bool
    result: dict
    outcomes: list[dict]


def review_workflow(evaluator, recovery_evaluator=None):
    async def evaluate(state, selected):
        try:
            result = await selected(**state["payload"])
            if result.get("score") not in (True, False) or not isinstance(result["score"], bool):
                raise ModelStageError("review", "invalid_schema")
            return {"result": {**result, "status": "completed"},
                    "outcomes": [*state.get("outcomes", []), {"kind": "completed"}]}
        except (ModelStageError, OutputParserException, ValidationError, APIError) as error:
            outcome = (error.outcome if isinstance(error, ModelStageError) else
                       {"role": "review", "kind": "invalid_schema",
                        "error_type": type(error).__name__})
            if isinstance(error, APIError):
                outcome = provider_outcome(error, "review")
            return {
                "result": {"status": "technical_error", "score": None,
                           "technical_error": outcome, "comment": ""},
                "outcomes": [*state.get("outcomes", []), outcome],
            }

    async def initial(state):
        return await evaluate(state, evaluator)

    async def recover(state):
        return await evaluate(state, recovery_evaluator)

    def next_stage(state):
        kind = state["result"].get("technical_error", {}).get("kind")
        return ("recover" if recovery_evaluator is not None and state["recovery_allowed"]
                and kind in {"output_limit", "invalid_schema"} else END)

    graph = StateGraph(ReviewState)
    graph.add_node("review", initial)
    graph.add_node("recover", recover)
    graph.add_edge(START, "review")
    graph.add_conditional_edges("review", next_stage, {"recover": "recover", END: END})
    graph.add_edge("recover", END)
    return graph.compile()
