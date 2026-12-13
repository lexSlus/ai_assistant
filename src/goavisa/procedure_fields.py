"""One source-bound field contract for text forms and Docling table headers."""

import copy
import re

from pydantic import BaseModel, Field

from goavisa.model_outcomes import ModelStageError, value_hash
from goavisa.procedure_policy import SourceWitness, valid_source_witnesses
from goavisa.schemas import StructuredReply
from goavisa.task_context import contains_quote


class FormFieldBinding(BaseModel):
    unit_id: str = Field(description="Original form unit belonging to this duty's form.")
    role: SourceWitness | None = Field(description=
        "Literal original identifying whose fields these are, or null for general form fields. "
        "Use an original unit witness; never infer a person's identity.")
    labels: list[str] = Field(description=
        "For a text form: exact field labels, including each concrete qualifier. "
        "Use separate bindings for different roles. For a table: [], because the server "
        "expands ALL original column headers, preserving coordinates.")


class PreparedReplyResult(StructuredReply):
    """Internal routing metadata survives validation; plain_reply exposes only public fields."""

    requirement_coverage: dict[str, list[int]]


def compile_form_fields(requirements, units):
    """Resolve each explicit binding; applicability/role meaning remain independently audited."""
    fields = {}
    for requirement in requirements:
        for binding in requirement["fields"]:
            uid, role = binding["unit_id"], binding["role"]
            unit = units.get(uid)
            location = {"requirement_id": requirement["id"], "unit_id": uid}
            if (unit is None or uid not in requirement["unit_ids"]
                    or role is not None and not valid_source_witnesses(
                        [role], units, requirement["unit_ids"],
                    )):
                raise ModelStageError("procedure", "invalid_field_binding", location)
            if unit["kind"] == "table":
                if binding["labels"] or not unit.get("column_headers"):
                    raise ModelStageError("procedure", "invalid_table_field_binding", location)
                labels = [(cell["label"], cell) for cell in unit["column_headers"]]
            else:
                if not binding["labels"] or any(
                    not contains_quote(unit["text"], label) for label in binding["labels"]
                ):
                    raise ModelStageError("procedure", "invalid_text_field_binding", location)
                labels = [(label, None) for label in binding["labels"]]
            for label, cell in labels:
                field = {"requirement_id": requirement["id"], "unit_id": uid,
                         "document_id": unit["document_id"], "role": role,
                         "label": label, "cell": cell, "source_ids": sorted({
                             *unit["source_ids"],
                             *(units[role["unit_id"]]["source_ids"] if role else []),
                         })}
                fid = "f_" + value_hash(field)[:16]
                if fid in fields:
                    raise ModelStageError("procedure", "duplicate_field_binding", location)
                fields[fid] = field
    return fields


def assemble_requirement_blocks(reply, plan):
    """Compile provider-validated keyed sections into the stable public reply shape."""
    if reply is None:
        return None
    reply = reply.model_dump() if hasattr(reply, "model_dump") else reply
    sections = reply.get("requirement_blocks", {})
    if set(sections) != {r["id"] for r in plan["requirements"]}:
        raise ModelStageError("agent", "invalid_requirement_blocks")
    ordered = sorted(plan["requirements"], key=lambda r: sections[r["id"]]["order"])
    assembled = {k: copy.deepcopy(v) for k, v in reply.items() if k != "requirement_blocks"}
    assembled["blocks"] = [{k: copy.deepcopy(v) for k, v in sections[r["id"]].items()
                            if k != "order"} for r in ordered]
    assembled["requirement_coverage"] = {
        r["id"]: [i] for i, r in enumerate(ordered)
    }
    return assembled


def field_checks(plan):
    requirements = {r["id"]: r for r in plan["requirements"]}
    return {fid: {
        **requirements[field["requirement_id"]], "id": fid,
        "parent_requirement_id": field["requirement_id"], "unit_ids": [field["unit_id"]],
        "action": "Explain this original field for its bound role and applicable duty.",
        "field_sources": [{"unit_id": field["unit_id"], "quote": field["label"]}],
        "form_field": field,
    } for fid, field in plan.get("form_fields", {}).items()}


def render_form_fields(reply, plan, known_sources):
    """Render labels under their explicit duty and role, before the independent source audit."""
    if reply is None:
        return None
    reply = reply.model_dump() if hasattr(reply, "model_dump") else reply
    fields = plan.get("form_fields", {})
    if not fields:
        return reply
    rendered = copy.deepcopy(reply)
    groups = {}
    for fid, field in fields.items():
        indices = reply["requirement_coverage"].get(field["requirement_id"], [])
        if (len(indices) != 1 or not set(field["source_ids"]) <= set(known_sources)):
            raise ModelStageError("agent", "invalid_form_field_placement")
        role = field["role"]["quote"] if field["role"] else None
        groups.setdefault((indices[0], field["unit_id"], role), []).append((fid, field))

    def escape(text):
        return re.sub(r"([\\`*_{}\[\]()#+.!|<>-])", r"\\\1", " ".join(text.split()))

    receipts = []
    for (index, uid, role), members in groups.items():
        block = rendered["blocks"][index]
        labels = "; ".join(escape(field["label"]) for _, field in members)
        block["text"] = block["text"].rstrip() + "\n\n- " + (
            escape(role) + ": " if role else ""
        ) + labels
        block["source_ids"] = list(dict.fromkeys([
            *block["source_ids"], *(sid for _, field in members for sid in field["source_ids"]),
        ]))
        receipts.append({"unit_id": uid, "block_index": index,
                         "field_ids": [fid for fid, _ in members]})
    rendered["rendered_form_fields"] = {"plan_hash": plan["hash"], "fields": receipts}
    return rendered
