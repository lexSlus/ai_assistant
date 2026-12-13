"""Lossless input projections for the source audit; never summaries or new verdicts."""

import json
from collections import Counter

from goavisa.model_outcomes import ModelStageError, value_hash

CITATION_ENCODING_RULES = """
cited_excerpts preserves each exact public citation boundary. An excerpt is either a literal
string or an object with parts in their original order: literal strings and unit_id references.
Expand a unit_id reference to that original unit's full text; concatenate all parts without
adding separators. The server verified exact reconstruction against the cited excerpt.
This encoding neither broadens the citation nor summarizes it. plan.form_uses.field_check_ids
points to the existing field_checks entries allocated to that use; their labels, roles and
owning duties are given there once. Inspect the originals for fields missing from that list.
"""


def encoded_size(value):
    return len(json.dumps(value, ensure_ascii=False))


def expand_excerpt(value, units):
    if isinstance(value, str):
        return value
    return "".join(part if isinstance(part, str) else units[part["unit_id"]]["text"]
                   for part in value["parts"])


def citation_projection(bundle, excerpts):
    """Replace exact whole-unit substrings only, retaining all residual text verbatim."""
    units = {u["id"]: u for u in bundle["units"]}
    if any(value_hash(u["text"]) != u["text_hash"] for u in units.values()):
        raise ModelStageError("review", "source_revision_mismatch")
    projected = {}
    for sid, text in excerpts.items():
        matches = []
        for uid, unit in units.items():
            original = unit["text"]
            if (not original or sid not in unit["source_ids"]
                    or encoded_size(original) <= encoded_size({"unit_id": uid}) + 2):
                continue
            offset = text.find(original)
            while offset >= 0:
                matches.append((offset, -len(original), uid))
                offset = text.find(original, offset + len(original))
        parts, cursor = [], 0
        for start, negative_length, uid in sorted(matches):
            if start < cursor:
                continue
            if start > cursor:
                parts.append(text[cursor:start])
            parts.append({"unit_id": uid})
            cursor = start - negative_length
        if cursor < len(text):
            parts.append(text[cursor:])
        candidate = {"parts": parts}
        projected[sid] = candidate if encoded_size(candidate) < encoded_size(text) else text
        if expand_excerpt(projected[sid], units) != text:
            raise ModelStageError("review", "citation_projection_mismatch")
    return projected, {"version": 1, "exact_reconstruction": True,
                       "source_hashes": {sid: value_hash(text) for sid, text in excerpts.items()},
                       "raw_characters": encoded_size(excerpts),
                       "projected_characters": encoded_size(projected)}


def form_projection(plan):
    """Reference already expanded field checks, preserving every use's allocation."""
    fields = plan["form_fields"]
    projected, assigned = [], []
    for use in plan["form_uses"]:
        bindings = [(f["requirement_id"], f) for f in use["fields"]]
        groups = plan["bundle"].get("reviewed_forms", {}).get(
            use["document_id"], {}).get("groups", {})
        bindings.extend((rid, groups[gid]) for gid, rid in use["group_owners"].items()
                        if rid is not None)
        ids = []
        for rid, binding in bindings:
            selected = [fid for fid, field in fields.items()
                        if field["requirement_id"] == rid
                        and field["document_id"] == use["document_id"]
                        and field["unit_id"] == binding["unit_id"]
                        and field["role"] == binding["role"]
                        and (not binding["labels"] or field["label"] in binding["labels"])]
            if not selected:
                raise ModelStageError("review", "form_projection_mismatch")
            ids.extend(selected)
        assigned.extend(ids)
        projected.append({**{k: v for k, v in use.items() if k != "fields"},
                          "field_check_ids": ids})
    if Counter(assigned) != Counter(fields.keys()):
        raise ModelStageError("review", "form_projection_mismatch")
    return projected
