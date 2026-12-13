"""User-scoped configuration of LangGraph's ready-made persistent store."""

from langchain.tools import ToolRuntime, tool

from goavisa.agent import UserContext


@tool
async def recall_preferences(runtime: ToolRuntime[UserContext]) -> dict:
    """Read preferences explicitly saved by this user; these are not document evidence."""
    items = await runtime.store.asearch((runtime.context.user_id, "preferences"), limit=30)
    return {
        "preferences": [{"key": item.key, **item.value} for item in items],
        "count": len(items),
        "status": "complete",
    }


@tool
async def remember_preference(key: str, value: str, runtime: ToolRuntime[UserContext]) -> str:
    """Persist a preference across future chats ONLY on an explicit long-term memory request.

    A request to remember a preference or update an already saved preference qualifies.
    Instructions for this answer (language, length, format, whether to use documents)
    and facts/corrections limited to this conversation do NOT authorize persistent memory.
    The conversation checkpoint already remembers them: do not call this tool for them.
    """
    if not key.strip() or len(key) > 80 or len(value) > 1000:
        return "Preference exceeds the allowed size or has an empty key."
    await runtime.store.aput((runtime.context.user_id, "preferences"), key, {"value": value})
    return "Preference saved for the current user."


@tool
async def forget_preference(key: str, runtime: ToolRuntime[UserContext]) -> str:
    """Remove a previously saved preference when the user asks to forget or delete it."""
    await runtime.store.adelete((runtime.context.user_id, "preferences"), key)
    return "Preference removed for the current user."


MEMORY_TOOLS = [recall_preferences, remember_preference, forget_preference]
