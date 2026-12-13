"""Bounded source-audit fan-out with LangGraph; only a complete merge is a verdict."""

import json
import operator
from typing import Annotated, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from openai import APIError
from pydantic import ConfigDict, ValidationError, create_model

from goavisa.model_ledger import current_ledger
from goavisa.model_outcomes import ModelStageError, provider_outcome, structured_stage, value_hash
from goavisa.procedure_review_workload import workload_groups
from goavisa.procedure_source_audit import source_coverage_schema, source_reconsideration_schema

PARTITION_RULES = """
This invocation is one part of a bounded source audit. Return source_coverage ONLY for
audit_partition.unit_ids. Other pending originals are assigned to separate parts, not accepted
or excluded. Read your assigned units in the context of the full originals and current plan;
check cross-clause conditions, form ownership and sequence using that shared context. Do not
redo the other parts' audit. Record cross-clause errors at YOUR affected original unit;
the other part owns its units' decisions. Reconsider
an earlier retained decision only for a concrete material mistake, with its explicit record.
Never refer same_exclusion_as to another pending part: its decision is unknown. Use a local
basis or a previously retained excluded basis allowed by the native schema. All parts must
finish; the server merges full coverage and validates dependencies before any final verdict.
Only the prior defects and limitations assigned in this part's schema require disposition.
audit_partition.workload lists assigned duties, form uses and fields to locate in the shared
plan. Its token measurement limits assigned material, not reasoning or semantic correctness.
"""


class PartState(TypedDict):
    pending: list[str]
    part_id: str
    results: Annotated[dict, operator.or_]


def selected_checks(name, original, keys):
    return create_model(name, **{key: (original.model_fields[key].annotation, ...)
                                 for key in keys})


def partition_jobs(schema, payload, plan, scope, limit, token_limit, count_tokens):
    # Every original remains visible as context. Assignment follows dependency groups.
    selected = set(scope["unit_ids"])
    ordered = [u["id"] for u in plan["bundle"]["units"] if u["id"] in selected]
    partitions = workload_groups(plan, payload, scope, limit, token_limit, count_tokens)
    groups = [p["unit_ids"] for p in partitions]
    owners = {uid: i for i, group in enumerate(groups) for uid in group}

    def owner(unit_ids):
        return min((owners[uid] for uid in unit_ids if uid in owners), default=0)

    prior = payload["review_history"]
    prior_owners = {key: owner(d["unit_ids"]) for key, d in prior.items()}
    gaps = {g["id"]: owner(g["unit_ids"]) for g in plan["limitations"]}
    jobs = []
    for i, ids in enumerate(groups):
        fields = {name: (field.annotation, field) for name, field in schema.model_fields.items()}
        origins = [*ids, *scope["retained"]]
        fields["source_coverage"] = (source_coverage_schema(plan, ids,
            exclusion_origin_ids=origins), ...)
        if "reconsiderations" in fields:
            fields["reconsiderations"] = (list[source_reconsideration_schema(
                plan, scope["retained"], exclusion_origin_ids=origins)], ...)
        if "prior_defects" in fields:
            fields["prior_defects"] = (selected_checks(f"Part{i}PriorDefects",
                schema.model_fields["prior_defects"].annotation,
                [key for key in prior if prior_owners[key] == i]), ...)
        fields["limitations"] = (selected_checks(f"Part{i}Limitations",
            schema.model_fields["limitations"].annotation,
            [key for key in gaps if gaps[key] == i]), ...)
        part_schema = create_model(f"SourceAuditPart{i}",
                                   __config__=ConfigDict(extra="forbid"), **fields)
        part_payload = {**payload,
            "review_history": {key: value for key, value in prior.items()
                               if prior_owners[key] == i},
            "audit_partition": {"index": i, "count": len(groups), "unit_ids": ids,
                                "workload": partitions[i]["workload"],
                                "other_pending_unit_ids": [uid for uid in ordered
                                                           if uid not in ids]}}
        if "audit_scope" in part_payload:
            part_payload["audit_scope"] = {**part_payload["audit_scope"], "unit_ids": ids,
                "previous_decisions": {uid: d for uid, d in
                    payload["audit_scope"]["previous_decisions"].items() if uid in ids}}
        jobs.append({"schema": part_schema, "payload": part_payload, "unit_ids": ids})
    return jobs


def result_receipt(key, result):
    receipt = {"input_hash": key, "result": result}
    return {**receipt, "hash": value_hash(receipt)}


def reusable_parts(history, jobs):
    restored = {}
    for review in history:
        partial = review.get("technical_error", {}).get("partial_source_audit", {})
        for key, receipt in partial.get("completed", {}).items():
            if key not in jobs or receipt.get("input_hash") != key:
                continue
            if receipt.get("hash") != value_hash({k: v for k, v in receipt.items() if k != "hash"}):
                continue
            try:
                parsed = jobs[key]["schema"].model_validate(receipt["result"])
            except (ValidationError, KeyError):
                continue
            restored[key] = result_receipt(key, parsed.model_dump(mode="json"))
    return restored


async def partitioned_review(model, schema, system, payload, plan, scope, history, policy, limit,
                             token_limit, max_concurrency=2):
    jobs = partition_jobs(schema, payload, plan, scope, limit, token_limit, model.get_num_tokens)
    by_id = {}
    for job in jobs:
        job["input_hash"] = value_hash({"policy": policy, "system": system + PARTITION_RULES,
            "payload": job["payload"], "schema": job["schema"].model_json_schema()})
        by_id[job["input_hash"]] = job
    restored = reusable_parts(history, by_id)
    pending = [key for key in by_id if key not in restored]
    ledger = current_ledger.get()
    if ledger:
        await ledger.require_remaining(len(pending), "review")

    async def run_part(state):
        key = state["part_id"]
        job = by_id[key]
        chain = ChatPromptTemplate.from_messages([
            ("system", system + PARTITION_RULES), ("human", "{payload}"),
        ]) | structured_stage(model, job["schema"], "review", preserve_refs=True)
        try:
            result = await chain.ainvoke({
                "payload": json.dumps(job["payload"], ensure_ascii=False)})
            receipt = result_receipt(key, result.model_dump(mode="json"))
        except (ModelStageError, APIError) as error:
            receipt = {"input_hash": key, "error": error.outcome
                       if isinstance(error, ModelStageError) else provider_outcome(error, "review")}
        return {"results": {key: receipt}}

    graph = StateGraph(PartState)
    graph.add_node("audit_part", run_part)
    graph.add_conditional_edges(START, lambda state: [
        Send("audit_part", {"part_id": key}) for key in state["pending"]] or END)
    graph.add_edge("audit_part", END)
    # Inherit the application's checkpointer and callbacks. Each Send has a stable
    # input identity; completed parts also survive handled errors in parent state.
    result = await graph.compile().ainvoke({"pending": pending, "results": restored},
                                           config={"max_concurrency": max_concurrency})
    completed = {key: receipt for key, receipt in result["results"].items() if "result" in receipt}
    failures = {key: receipt["error"] for key, receipt in result["results"].items()
                if "error" in receipt}
    if failures or set(completed) != set(by_id):
        raise ModelStageError("review", "partition_incomplete", {
            "partial_source_audit": {"version": 1, "completed": completed,
                                     "required": list(by_id), "failures": failures}})
    merged = {"source_coverage": {}, "limitations": {}}
    revisions, decision_parts = {}, {}
    for key in by_id:
        part = completed[key]["result"]
        decision_parts.update(dict.fromkeys(part["source_coverage"], key))
        for name in ("source_coverage", "limitations", "prior_defects"):
            if name in part:
                if merged.setdefault(name, {}).keys() & part[name].keys():
                    raise ModelStageError("review", "duplicate_partition_assignment")
                merged[name].update(part[name])
        for revision in part.get("reconsiderations", []):
            uid = revision["unit_id"]
            if uid in revisions and revisions[uid]["decision"] != revision["decision"]:
                raise ModelStageError("review", "partition_disagreement", {"unit_id": uid})
            revisions[uid] = revision
            decision_parts[uid] = key
    if "reconsiderations" in schema.model_fields:
        merged["reconsiderations"] = list(revisions.values())
    # An alias emitted by one part cannot endorse a basis changed by another part
    # whose output it never saw. Keep disagreements explicit; never reconcile meaning
    # with last-writer-wins or treat simultaneous generation as a shared judgment.
    decisions = {**merged["source_coverage"], **{
        uid: revision["decision"] for uid, revision in revisions.items()}}
    for uid, decision in decisions.items():
        origin = decision.get("same_exclusion_as") if isinstance(decision, dict) else None
        if (origin in revisions and decision_parts[uid] != decision_parts[origin]
                and scope["retained"].get(origin) != revisions[origin]["decision"]):
            raise ModelStageError("review", "partition_disagreement", {
                "unit_id": uid, "basis_unit_id": origin})
    # Validate the original complete assessment before the shared semantic validators.
    merged = schema.model_validate(merged).model_dump(mode="json")
    merged["partition_receipt"] = {"version": 1, "parts": [
        {"input_hash": key, "unit_ids": by_id[key]["unit_ids"],
         "workload": by_id[key]["payload"]["audit_partition"]["workload"],
         "result_hash": completed[key]["hash"], "reused": key in restored}
        for key in by_id], "new_calls": len(pending)}
    return merged
