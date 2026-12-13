"""Bound review assignments by source dependencies and measurable assigned material."""

import json
from collections import Counter

from langchain_classic.chains.combine_documents.reduce import split_list_of_docs
from langchain_core.documents import Document

from goavisa.model_outcomes import ModelStageError, value_hash
from goavisa.procedure_forms import form_requirement_ids


def dependency_groups(plan, unit_ids):
    """Co-locate duties with owned form fields, not every evidence dependency.

    Assignment ownership differs from evidence visibility: all originals remain in
    every part's context. Conditions, supporting tables and cross-document references
    can have their own reviewers without transitively merging the corpus into one job.
    The independent audit invalidation graph still tracks all those dependencies.
    """
    units = plan["bundle"]["units"]
    edges = {u["id"]: set() for u in units}

    def connect(ids):
        ids = list(dict.fromkeys(ids))
        for left, right in zip(ids, ids[1:], strict=False):
            edges[left].add(right)
            edges[right].add(left)

    duties = {r["id"]: r for r in plan["requirements"]}
    for requirement in duties.values():
        connect([requirement["governing_unit_id"],
                 *(f["unit_id"] for f in requirement["fields"]),
                 *(f["role"]["unit_id"] for f in requirement["fields"] if f["role"])])
    for use in plan["form_uses"]:
        connect([*(duties[rid]["governing_unit_id"] for rid in sorted(form_requirement_ids(use))),
                 *(u["id"] for u in units if u["document_id"] == use["document_id"])])
    selected, seen, groups = set(unit_ids), set(), []
    for unit in units:
        if unit["id"] in seen:
            continue
        pending, component = [unit["id"]], set()
        while pending:
            uid = pending.pop()
            if uid in component:
                continue
            component.add(uid)
            pending.extend(edges[uid] - component)
        seen.update(component)
        assigned = [u["id"] for u in units if u["id"] in component & selected]
        if assigned:
            groups.append(assigned)
    if Counter(uid for group in groups for uid in group) != Counter(list(unit_ids)):
        raise ModelStageError("review", "invalid_partition_scope")
    return groups


def assigned_material(plan, payload, unit_ids, scope_ids):
    """A workload proxy, not a prediction of reasoning tokens or a context truncation."""
    selected, scope = set(unit_ids), set(scope_ids)
    requirements = {r["id"] for r in plan["requirements"]
                    if r["governing_unit_id"] in selected}
    documents = {u["document_id"] for u in plan["bundle"]["units"] if u["id"] in selected}

    def touches(ids):
        # A prior/gap whose originals are retained still has one assigned reviewer.
        # Counting it in each candidate group is a conservative planning bound.
        return bool(selected.intersection(ids)) or not scope.intersection(ids)

    return {"originals": [u for u in payload["originals"]["units"] if u["id"] in selected],
        "requirements": [r for r in payload["plan"]["requirements"] if r["id"] in requirements],
        "field_checks": {fid: f for fid, f in payload["field_checks"].items()
                         if f["unit_id"] in selected or f["role"]
                         and f["role"]["unit_id"] in selected},
        "form_uses": [use for use in payload["plan"]["form_uses"]
                      if use["owner_requirement_id"] in requirements
                      or use["document_id"] in documents],
        "prior_defects": {key: d for key, d in payload["review_history"].items()
                          if touches(d["unit_ids"])},
        "limitations": [g for g in plan["limitations"] if touches(g["unit_ids"])]}


def workload_groups(plan, payload, scope, unit_limit, token_limit, count_tokens):
    """Use LangChain's bounded list splitter on indivisible dependency components."""
    components = dependency_groups(plan, scope["unit_ids"])
    if not components:
        return [{"unit_ids": [], "workload": {"tokens": 0, "token_limit": token_limit}}]
    cache = {}

    def measure(ids):
        key = tuple(ids)
        if key not in cache:
            material = assigned_material(plan, payload, ids, scope["unit_ids"])
            cache[key] = {"tokens": count_tokens(json.dumps(material, ensure_ascii=False)),
                "token_limit": token_limit, "material_hash": value_hash(material),
                "requirement_ids": [r["id"] for r in material["requirements"]],
                "form_use_ids": [use["id"] for use in material["form_uses"]],
                "field_check_ids": list(material["field_checks"])}
        return cache[key]

    def ids_of(docs):
        return [uid for doc in docs for uid in doc.metadata["unit_ids"]]

    def length(docs):
        ids = ids_of(docs)
        # Both ceilings are hard. The splitter accepts a cumulative length function;
        # the normalized maximum keeps its one-dimensional contract.
        return max(len(ids) / unit_limit, measure(ids)["tokens"] / token_limit)

    docs = [Document(page_content="", metadata={"unit_ids": ids}) for ids in components]
    for doc in docs:
        ids = doc.metadata["unit_ids"]
        if length([doc]) > 1:
            # Never cut a source unit, silently ignore a limit, or automatically pay
            # for an oversized component. Report the actual unsatisfied policy.
            raise ModelStageError("review", "audit_component_over_budget", {
                "unit_ids": ids, "unit_limit": unit_limit, "workload": measure(ids)})
    groups = []
    for subset in split_list_of_docs(docs, length, 1):
        ids = ids_of(subset)
        groups.append({"unit_ids": ids, "workload": measure(ids)})
    if (Counter(uid for group in groups for uid in group["unit_ids"]) != Counter(scope["unit_ids"])
            or any(len(g["unit_ids"]) > unit_limit or g["workload"]["tokens"] > token_limit
                   for g in groups)):
        raise ModelStageError("review", "invalid_partition_workload")
    return groups
