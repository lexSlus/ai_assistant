"""Standard LangGraph updates delivered through sse-starlette; drafts stay private."""

import asyncio
import json

from fastapi import HTTPException
from sse_starlette.sse import EventSourceResponse


async def invoke_agent(agent, value, config, context, progress=None):
    if progress is None:
        return await agent.ainvoke(value, config, context=context)
    result = None
    async for mode, event in agent.astream(
        value, config, context=context, stream_mode=["updates", "values"]
    ):
        if mode == "values":
            result = event
        else:
            nodes = set(event)
            if "DocumentContextMiddleware.before_agent" in nodes:
                await progress("Готую відповідь…")
            elif "model" in nodes:
                messages = event["model"].get("messages", [])
                if any(getattr(m, "tool_calls", []) for m in messages):
                    await progress("Читаю документи…")
                else:
                    await progress("Перевіряю відповідь…")
            elif "tools" in nodes:
                await progress("Опрацьовую знайдені дані…")
    return result


def chat_event_response(app, request):
    queue = asyncio.Queue()

    async def progress(message, conversation_id=None):
        await queue.put(
            (
                "progress",
                {
                    "message": message,
                    "request_id": str(request.request_id),
                    "conversation_id": conversation_id,
                },
            )
        )

    async def run():
        from goavisa.turns import execute_turn

        try:
            result = await execute_turn(app, request, progress=progress)
            await queue.put(("result", result.model_dump(mode="json")))
        except HTTPException as error:
            await queue.put(("error", {"status": error.status_code, "detail": error.detail}))
        except Exception:
            await queue.put(("error", {"status": 500, "detail": "assistant_internal_error"}))
        finally:
            await queue.put(None)

    async def events():
        task = asyncio.create_task(run())
        # Keep accepted work alive when the client disconnects; idempotency recovers it.
        app.state.active_turns.add(task)
        task.add_done_callback(app.state.active_turns.discard)
        while (item := await queue.get()) is not None:
            name, payload = item
            yield {"event": name, "data": json.dumps(payload, ensure_ascii=False)}

    return EventSourceResponse(events(), ping=10, headers={"Cache-Control": "no-cache"})
