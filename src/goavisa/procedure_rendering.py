"""Render a source-bound procedure without a second semantic generation."""

import re

from goavisa.model_outcomes import ModelStageError
from goavisa.procedure_fields import render_form_fields
from goavisa.schemas import CitedReply, StructuredReply, plain_reply


def renderable_request(retrieval):
    """Only a single procedural explanation; other requested deliverables keep their path."""
    task = retrieval.get("intent", {})
    return (task.get("scope") == "document" and task.get("content_kind") == "instruction"
            and task.get("needs_full_document") is True
            and task.get("output_format") in {"answer", "instruction"}
            and not task.get("content_requirements") and not task.get("requirements")
            and len(retrieval.get("query_results", [])) <= 1)


def can_render_procedure(plan):
    return (plan.get("status") in {"ready", "incomplete"} and bool(plan.get("requirements"))
            and all(r["condition_kind"] != "unknown" for r in plan["requirements"])
            and (plan["status"] == "ready" or bool(plan["limitations"])))


def render_procedure(plan, known_sources):
    if not can_render_procedure(plan):
        raise ModelStageError("procedure", "render_requires_prepared_plan")

    def text(value):
        # Content is literal data, never model-generated Markdown/citation syntax.
        return re.sub(r"([\\`*_{}\[\]()#+.!|<>-])", r"\\\1", " ".join(value.split()))

    blocks, coverage = [], {}
    for requirement in sorted(plan["requirements"], key=lambda r: r["order"]):
        if not set(requirement["source_ids"]) <= set(known_sources):
            raise ModelStageError("procedure", "render_source_not_admitted")
        index = len(blocks)
        action = text(requirement["action"])
        if requirement["actor"]:
            action = f"**{text(requirement['actor'])}**: {action}"
        if requirement["condition"]:
            action = f"*{text(requirement['condition'])}*\n\n{action}"
        blocks.append({"text": action, "source_ids": requirement["source_ids"]})
        coverage[requirement["id"]] = [index]
    units = {u["id"]: u for u in plan["bundle"]["units"]}
    for gap in plan["limitations"]:
        sources = sorted({sid for uid in gap["unit_ids"] for sid in units[uid]["source_ids"]})
        if not set(sources) <= set(known_sources):
            raise ModelStageError("procedure", "render_source_not_admitted")
        blocks.append({"text": text(gap["detail"]), "source_ids": sources})
    reply = {**StructuredReply(blocks=blocks,
                status="resolved" if plan["status"] == "ready" else "partial").model_dump(),
             "requirement_coverage": coverage}
    reply = render_form_fields(reply, plan, known_sources)
    reply["rendered_procedure"] = {"plan_hash": plan["hash"], "version": 1}
    CitedReply.model_validate(plain_reply(reply).model_dump())
    return reply


def rendered_preparation_defects(review, plan, reply):
    """A semantic defect in a direct projection must be repaired at its source plan."""
    defects = list(review.get("preparation_defects", []))
    assessment = review.get("checks", {}).get("prepared_procedure", {})
    requirements = {r["id"]: r for r in plan["requirements"]}
    fields = plan.get("form_fields", {})
    disputed = {rid for d in defects for rid in d["requirement_ids"]}
    affected = {}
    for check in assessment.get("requirements", []):
        if check["verdict"] == "covered":
            continue
        rid = check["requirement_id"]
        rid = fields[rid]["requirement_id"] if rid in fields else rid
        affected.setdefault(rid, []).append(check["detail"])
    for check in assessment.get("blocks", []):
        if check["verdict"] != "supported":
            for rid, indices in reply["requirement_coverage"].items():
                if check["index"] in indices:
                    affected.setdefault(rid, []).append(check["detail"])
    for rid, details in affected.items():
        if rid not in disputed:
            defects.append({"kind": "wrong_requirement", "requirement_ids": [rid],
                            "unit_ids": requirements[rid]["unit_ids"],
                            "basis": "source_contradiction", "user_quote": None,
                            "detail": "Directly rendered requirement failed source review: "
                                      + " ".join(dict.fromkeys(details))})
    return defects
