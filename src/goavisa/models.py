"""Provider integrations shared by every model role, with no implicit escalation."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from openai import APIConnectionError, APITimeoutError
from typing_extensions import TypedDict

from goavisa.settings import Settings


def retryable_model_error(error):
    # A timed-out generation may still be running/billed at the provider.
    return isinstance(error, APIConnectionError) and not isinstance(error, APITimeoutError)


def model_stage(runnable, name):
    """A standalone model stage uses the same retry policy as the agent middleware."""
    class StageState(TypedDict):
        inputs: dict
        result: dict

    async def call(state):
        return {"result": await runnable.ainvoke(state["inputs"])}

    graph = StateGraph(StageState)
    graph.add_node(name, call, retry_policy=RetryPolicy(
        max_attempts=2, retry_on=retryable_model_error, initial_interval=1.0,
    ))
    graph.add_edge(START, name)
    graph.add_edge(name, END)
    return (RunnableLambda(lambda inputs: {"inputs": inputs})
            | graph.compile(checkpointer=False)
            | RunnableLambda(lambda state: state["result"]))


def model_for(settings: Settings, role: str = "agent") -> BaseChatModel:
    policy = settings.model_policy()
    name = getattr(policy, f"{role}_model", None) or policy.openai_model
    output_tokens = (getattr(policy, f"{role}_max_output_tokens", None)
                     or policy.max_output_tokens)
    if policy.model_provider == "ollama":
        return init_chat_model(
            name,
            model_provider="ollama",
            base_url=settings.ollama_base_url,
            num_predict=output_tokens,
            client_kwargs={"timeout": policy.model_timeout},
            async_client_kwargs={"timeout": policy.model_timeout},
            metadata={"goavisa_model_role": role},
        )
    options = {}
    if policy.model_api == "responses":
        options = {
            "use_responses_api": True,
            "reasoning": {
                "effort": policy.query_reasoning_effort if role == "query"
                else policy.reasoning_effort
            },
            "include": ["reasoning.encrypted_content"],
            "store": False,
        }
    else:
        options["use_responses_api"] = False
    return init_chat_model(
        name,
        model_provider="openai",
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        max_tokens=output_tokens,
        timeout=policy.model_timeout,
        max_retries=0,
        metadata={"goavisa_model_role": role},
        **options,
    )
