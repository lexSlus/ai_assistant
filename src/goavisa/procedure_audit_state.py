"""Dependency-bound semantic decisions persisted by the agent's existing checkpointer.

This module owns invalidation, not storage or model execution. Only exact rendered plans
can reuse decisions. Source text and the complete current plan remain visible to the judge.
"""

from copy import deepcopy

from goavisa.model_outcomes import ModelStageError, value_hash
from goavisa.procedure_exclusions import exclusion_evidence, exclusion_unit_ids, resolve_exclusions
from goavisa.procedure_forms import form_requirement_ids
from goavisa.procedure_source_audit import source_coverage_defects

AUDIT_VERSION = 7
READABLE_VERSIONS = {3, 4, 5, 6, AUDIT_VERSION}
PLAN_KEYS = ("requirements", "references", "limitations", "form_uses")


def audit_binding(plan, policy, *, version=AUDIT_VERSION):
    # Recompute from contents: never trust an archival bundle.hash alone. Read receipts
    # are execution metadata; reviewed form metadata and original revisions are evidence.
    return value_hash({"version": version, "policy": policy,
                       "contract": plan["version"], "bundle": {
                           k: v for k, v in plan["bundle"].items()
                           if k not in {"hash", "read_receipts"}}})


def snapshot_valid(snapshot):
    return (isinstance(snapshot, dict) and snapshot.get("version") in READABLE_VERSIONS
            and snapshot.get("hash") == value_hash({
                k: v for k, v in snapshot.items() if k != "hash"}))


def exclusion_receipts(coverage, bundle):
    return {uid: {"basis_unit_id": origin,
                  **exclusion_evidence(exclusion, uid, bundle, "review")}
            for uid, (origin, exclusion) in resolve_exclusions(coverage, "review").items()}


def audit_snapshot(plan, policy, citations, assessment):
    snapshot = {"version": AUDIT_VERSION, "policy": policy,
                "binding": audit_binding(plan, policy),
                "plan": {k: deepcopy(plan[k]) for k in PLAN_KEYS},
                "plan_hash": plan["hash"],
                "citations": {sid: value_hash(text) for sid, text in citations.items()},
                "coverage": deepcopy(assessment["source_coverage"]),
                "exclusion_evidence": exclusion_receipts(assessment["source_coverage"],
                                                         plan["bundle"]),
                "defects": deepcopy(assessment["preparation_defects"])}
    return {**snapshot, "hash": value_hash(snapshot)}


def audit_scope(plan, policy, citations, history, *, rendered):
    """Conservative invalidation of existing decisions, with no semantic keyword rules."""
    all_units = {u["id"] for u in plan["bundle"]["units"]}

    def full(reason):
        return {"mode": "full", "reason": reason, "unit_ids": sorted(all_units),
                "retained": {}, "previous": None}

    if not rendered:
        return full("authored_answer")
    previous = next((r.get("checks", {}).get("prepared_procedure", {})
                     for r in reversed(history) if r.get("status") == "completed"), {})
    snapshot = previous.get("source_audit")
    if not snapshot_valid(snapshot):
        return full("no_compatible_checkpoint")
    if snapshot["version"] != AUDIT_VERSION:
        return full("source_decision_contract_changed")
    if previous.get("coverage_origin") != "verified_renderer_projection":
        return full("previous_authored_answer")
    if snapshot["binding"] != audit_binding(plan, policy, version=snapshot["version"]):
        return full("task_sources_or_policy_changed")
    old = snapshot["plan"]
    old_plan = {**plan, **old, "hash": snapshot["plan_hash"]}
    try:
        require_audit_snapshot(previous, old_plan)
        source_coverage_defects(snapshot["coverage"], old_plan)
    except (ModelStageError, KeyError, TypeError):
        return full("invalid_checkpoint_bindings")
    before = {r["id"]: r for r in old["requirements"]}
    after = {r["id"]: r for r in plan["requirements"]}
    changed = {rid for rid in before.keys() | after.keys()
               if before.get(rid) != after.get(rid)}
    # A change to one form invalidates its owning/allocated duties and the whole
    # original form, including previously unselected fields. Other forms are retained
    # only when no source/duty/reference dependency connects them to this change.
    forms = {value_hash(use): use for use in [*old["form_uses"], *plan["form_uses"]]}
    changed_forms = ({value_hash(use) for use in old["form_uses"]}
                     ^ {value_hash(use) for use in plan["form_uses"]})
    affected = set()
    for key in changed_forms:
        use = forms[key]
        changed.update(form_requirement_ids(use))
        affected.update(u["id"] for u in plan["bundle"]["units"]
                        if u["document_id"] == use["document_id"])
    references = {ref["id"]: ref for ref in plan["bundle"]["references"]}
    previous_refs = {r["reference_id"]: r for r in old["references"]}
    current_refs = {r["reference_id"]: r for r in plan["references"]}
    for rid in previous_refs.keys() | current_refs.keys():
        if previous_refs.get(rid) != current_refs.get(rid):
            reference = references[rid]
            affected.add(reference["unit_id"])
            affected.update(u["id"] for u in plan["bundle"]["units"]
                            if u["document_id"] in reference["candidate_document_ids"])
    previous_gaps = {value_hash(g): g for g in old["limitations"]}
    current_gaps = {value_hash(g): g for g in plan["limitations"]}
    for key in previous_gaps.keys() ^ current_gaps.keys():
        affected.update((previous_gaps.get(key) or current_gaps[key])["unit_ids"])
    plan_changed = old != {k: plan[k] for k in PLAN_KEYS}
    # Sequence is a relation between duties, not just a property of one source clause.
    if any(before[rid]["order"] != after[rid]["order"] for rid in before.keys() & after.keys()):
        return full("existing_duty_order_changed")
    current_citations = {sid: value_hash(text) for sid, text in citations.items()}
    changed_citations = {sid for sid in snapshot["citations"].keys() | current_citations.keys()
                         if snapshot["citations"].get(sid) != current_citations.get(sid)}
    duties = [*before.values(), *after.values()]
    changed.update(r["id"] for r in duties
                   if changed_citations.intersection(r["source_ids"]))
    decision_dependencies = set(changed)
    affected.update(uid for r in duties
                    if r["id"] in changed or changed_citations.intersection(r["source_ids"])
                    for uid in r["unit_ids"])
    for defect in snapshot["defects"]:
        decision_dependencies.update(defect["requirement_ids"])
        affected.update(defect["unit_ids"])
        affected.update(uid for r in duties if r["id"] in defect["requirement_ids"]
                        for uid in r["unit_ids"])
    for uid, decision in snapshot["coverage"].items():
        if isinstance(decision, dict) and (
            "missing" in decision or "issues" in decision
            or (plan_changed and "context" in decision and "depends_on" not in decision)
        ):
            # Legacy contexts did not declare dependencies. Re-audit conservatively;
            # never retrofit an empty dependency list into an old model verdict.
            affected.add(uid)
    exclusions = resolve_exclusions(snapshot["coverage"], "review")
    while True:
        # Rechecking a shared original does not change every duty citing it. Follow
        # actual mutations and explicit decision dependencies, not an undirected
        # source/duty connected component. All originals stay visible, and explicit
        # reconsiderations can still challenge any retained semantic decision.
        expanded = set(affected)
        expanded |= {uid for uid, (origin, exclusion) in exclusions.items()
                     if affected.intersection({origin, *exclusion_unit_ids(exclusion, uid)})}
        # Whole forms were seeded above for actual allocation/owner changes. Merely
        # rechecking an old context decision does not mutate another form's fields.
        expanded.update(uid for uid, decision in snapshot["coverage"].items()
                        if isinstance(decision, dict)
                        and decision_dependencies.intersection(decision.get("depends_on", [])))
        if expanded == affected:
            break
        affected = expanded
    retained = {uid: decision for uid, decision in snapshot["coverage"].items()
                if uid not in affected}
    mode = "incremental" if retained else "full"
    if not affected and old == {k: plan[k] for k in PLAN_KEYS}:
        mode = "unchanged"
    return {"mode": mode, "reason": "dependency_closure", "unit_ids": sorted(affected),
            "retained": retained, "previous": previous,
            "parent_hash": snapshot["hash"], "changed_requirement_ids": sorted(changed),
            "legacy_context_rechecks": sorted(uid for uid, d in snapshot["coverage"].items()
                if uid in affected and isinstance(d, dict) and "context" in d
                and "depends_on" not in d)}


def merge_source_decisions(scope, fresh, reconsiderations, plan):
    if set(fresh) != set(scope["unit_ids"]):
        raise ModelStageError("review", "invalid_incremental_coverage")
    merged = {**scope["retained"], **fresh}
    revisions, seen = [], set()
    units = {u["id"] for u in plan["bundle"]["units"]}
    for revision in reconsiderations:
        uid = revision["unit_id"]
        if (uid not in scope["retained"] or uid in seen
                or (revision["decision"] == scope["retained"][uid]
                    and not (isinstance(revision["decision"], dict)
                             and "same_exclusion_as" in revision["decision"]))
                or not revision["reason"].strip()
                or not revision["evidence_unit_ids"]
                or not set(revision["evidence_unit_ids"]) <= units):
            raise ModelStageError("review", "invalid_source_reconsideration")
        seen.add(uid)
        merged[uid] = revision["decision"]
        revisions.append({**revision, "previous": scope["retained"][uid]})
    # Changing a shared basis also changes every alias's meaning. Require a fresh
    # decision for each dependent unit; an unchanged alias may explicitly endorse it.
    previous = (scope.get("previous") or {}).get("source_coverage", {})
    for uid, (origin, _) in resolve_exclusions(merged, "review").items():
        if (uid in scope["retained"] and uid not in seen
                and previous.get(origin) != merged[origin]):
            raise ModelStageError("review", "exclusion_dependents_require_review", {"unit_id": uid})
    # A scoped result must reconstruct a valid FULL audit, including reverse coverage.
    # Returning only the subset never passes the delivery gate.
    defects = source_coverage_defects(merged, plan)
    changes = [{"unit_id": uid, "previous": previous[uid], "current": decision}
               for uid, decision in fresh.items()
               if uid in previous and previous[uid] != decision]
    receipt = {k: scope[k] for k in ("mode", "reason", "unit_ids")}
    receipt.update(parent_hash=scope.get("parent_hash"),
                   retained_unit_ids=sorted(set(scope["retained"]) - seen),
                   reconsiderations=revisions, changed_decisions=changes)
    return merged, defects, receipt


def require_audit_snapshot(assessment, plan):
    snapshot = assessment.get("source_audit")
    if (not snapshot_valid(snapshot) or snapshot["plan_hash"] != plan["hash"]
            or snapshot["binding"] != audit_binding(plan, snapshot["policy"],
                                                    version=snapshot["version"])
            or snapshot["plan"] != {k: plan[k] for k in PLAN_KEYS}
            or snapshot["coverage"] != assessment.get("source_coverage")
            or snapshot.get("exclusion_evidence") != exclusion_receipts(
                assessment.get("source_coverage", {}), plan["bundle"])
            or snapshot["defects"] != assessment.get("preparation_defects")):
        raise ModelStageError("review", "source_audit_snapshot_mismatch")
