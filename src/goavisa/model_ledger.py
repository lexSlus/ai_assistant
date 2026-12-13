"""One observable call budget across resolver, author, reviewer and recovery chains."""

import asyncio
from contextvars import ContextVar

from langchain_core.callbacks import AsyncCallbackHandler
from openai import APIError

from goavisa.model_outcomes import ModelStageError, provider_outcome, value_hash

current_ledger = ContextVar("goavisa_model_ledger", default=None)


class ModelCallLedger(AsyncCallbackHandler):
    raise_error = True

    def __init__(self, limit, *, store=None, owner_id=None, request_id=None):
        self.limit = limit
        self.calls = {}
        self.denied = []
        self.store = store
        self.namespace = (str(owner_id), "model_attempts")
        self.key = str(request_id)
        self.loaded = False
        self.lock = asyncio.Lock()

    async def restore(self):
        if not self.loaded and self.store is not None:
            saved = await self.store.aget(self.namespace, self.key)
            if saved:
                self.calls = saved.value.get("calls", {})
                self.denied = saved.value.get("denied", [])
                self.limit = min(self.limit, saved.value.get("limit", self.limit))
        self.loaded = True

    async def persist(self):
        if self.store is not None:
            await self.store.aput(self.namespace, self.key, self.snapshot())

    @property
    def remaining(self):
        return max(0, self.limit - len(self.calls))

    async def require_remaining(self, count, role):
        async with self.lock:
            await self.restore()
            if self.remaining < count:
                self.denied.append({"role": role, "reason": "completion_budget_reserved",
                                    "remaining": self.remaining, "required": count})
                await self.persist()
                raise ModelStageError(role, "completion_budget_reserved", {
                    "remaining": self.remaining, "required": count,
                })

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        async with self.lock:
            await self.restore()
            role = (metadata or {}).get("goavisa_model_role", "unknown")
            reserve = (metadata or {}).get("goavisa_completion_reserve",
                2 if role in {"query", "procedure", "summary"} else 0)
            if self.remaining <= reserve:
                reason = ("total_model_call_limit" if not self.remaining
                          else "completion_budget_reserved")
                self.denied.append({"role": role, "reason": reason})
                await self.persist()
                raise ModelStageError(role, reason, {"limit": self.limit})
            params = kwargs.get("invocation_params", {})
            input_hash = value_hash(messages)
            self.calls[str(run_id)] = {
                "role": role, "status": "started", "usage": None,
                "completion_reserve": reserve,
                "input_hash": input_hash,
                "same_context_as": [key for key, entry in self.calls.items()
                                    if entry.get("input_hash") == input_hash],
                "model": params.get("model") or params.get("model_name"),
                "reasoning_effort": (params.get("reasoning_effort")
                                     or (params.get("reasoning") or {}).get("effort")),
                "output_limit": params.get("max_tokens") or params.get("max_completion_tokens"),
            }
            # Persist the reservation BEFORE sending. A crash/timeout never refunds it.
            await self.persist()

    async def on_llm_end(self, response, *, run_id, **kwargs):
        entry = self.calls.get(str(run_id))
        if entry is None:
            return
        entries = [getattr(g, "message", None) for group in response.generations for g in group]
        usages = [m.usage_metadata for m in entries if m is not None and m.usage_metadata]
        entry.update(status="returned", usage=usages or None)
        async with self.lock:
            await self.persist()

    async def on_llm_error(self, error, *, run_id, **kwargs):
        if str(run_id) in self.calls:
            entry = self.calls[str(run_id)]
            entry.update(status="error", error_type=type(error).__name__)
            if isinstance(error, APIError):
                entry["error_outcome"] = provider_outcome(error, entry["role"])
            async with self.lock:
                await self.persist()

    def snapshot(self):
        return {"limit": self.limit, "started_calls": len(self.calls),
                "calls": self.calls, "denied": self.denied}
