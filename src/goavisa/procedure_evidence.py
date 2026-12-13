"""Original structural units and explicit dependencies; no generated source text."""

import asyncio
import re

from goavisa.document_reads import document_coverage, read_complete_document
from goavisa.evidence import source_records
from goavisa.model_outcomes import value_hash
from goavisa.procedure_catalog import APPENDIX, ProcedureCatalog, family
from goavisa.research_state import reading_state
from goavisa.task_context import contains_quote


def structural_units(document, sources):
    """Group layout continuations; a unit is evidence, not automatically an obligation."""
    rows = [s for s in sources if s.get("document_id") == document["document_id"]
            and s.get("revision_id") in {None, document["revision_id"]}]
    groups = []
    for item in document["content"]:
        text = item.get("text", "")
        if item["type"] == "table":
            text = "\n".join(" | ".join(row) for row in item["cells"])
        continuation = (not item.get("marker") and item["type"] == "text"
                        and (re.fullmatch(r"[\s_…\.\-]+", text)
                             or (text.startswith("(") and text.endswith(")"))))
        if continuation and groups and groups[-1]["kind"] == "text":
            groups[-1]["text"] += "\n" + text
            groups[-1]["item_refs"].append(item["item_ref"])
        else:
            groups.append({"text": text, "marker": item.get("marker", ""),
                           "item_refs": [item["item_ref"]], "kind": item["type"],
                           "label": item.get("label"),
                           **({"column_headers": item.get("column_headers", [])}
                              if item["type"] == "table" else {})})
    units = []
    for group in groups:
        refs = set(group["item_refs"])
        ids = [s["source_id"] for s in rows if refs.intersection(s.get("item_refs", []))]
        binding = "doc_items"
        if not ids and group["label"] in {"section_header", "title"}:
            # Docling's chunker carries headings in meta.headings, outside doc_items.
            # An operative clause can itself be a heading. Require both that framework
            # metadata and the literal text in the authorized, revision-bound excerpt.
            ids = [s["source_id"] for s in rows if group["text"] in s.get("headings", [])
                   and contains_quote(s["text"], group["text"])]
            binding = "headings"
        if not ids:
            raise ValueError("procedure_unit_without_original_chunk:"
                             f"{document['document_id']}:{group['item_refs']}")
        units.append({"id": "u_" + value_hash([document["revision_id"], group["item_refs"]])[:12],
                      "document_id": document["document_id"],
                      "revision_id": document["revision_id"], "source": document["source"],
                      **group, "source_ids": list(dict.fromkeys(ids)),
                      "source_binding": binding,
                      "text_hash": value_hash(group["text"])})
    return units


async def prepare_evidence(settings, state, reader):
    initial = state["retrieval"]
    primary = set(initial.get("research_scope", {}).get("primary_document_ids", []))
    catalog = await ProcedureCatalog.load(settings, initial)
    by_id = {doc["document_id"]: doc for doc in catalog.documents.values()}
    if not primary or not primary <= by_id.keys():
        raise ValueError("procedure_primary_not_in_publication")
    sources = list(source_records(initial.get("matches", [])))
    # Include originals read during this turn, never earlier-turn model prose.
    from goavisa.answer_review import current_source_evidence

    for item in current_source_evidence(state):
        sources.extend(source_records(item["result"]))
    sources = list({s["source_id"]: s for s in sources}.values())
    complete = {d["document_id"] for d in reading_state(state)["documents"] if d["complete"]}
    selected, processed, links = set(primary), set(), []
    receipts = []
    while selected - processed:
        if len(selected) > settings.procedure_max_documents:
            raise ValueError("procedure_dependency_document_limit")
        missing = sorted(selected - complete)
        pages = await asyncio.gather(*(read_complete_document(reader, doc) for doc in missing))
        for page in pages:
            rows = page["chunks"]
            if not document_coverage(rows, page["document_id"],
                                     revision_id=by_id[page["document_id"]]["revision_id"])["complete"]:
                raise ValueError("procedure_reference_read_incomplete")
            old = {s["source_id"] for s in sources}
            receipts.append({"document_id": page["document_id"],
                             "new_source_count": len({r["source_id"] for r in rows} - old)})
            sources.extend(rows)
            complete.add(page["document_id"])
        # Follow explicit appendix references with bounded closure. Candidate identity
        # does not assert applicability: the preparation model must assess the clause.
        for did in sorted(selected - processed):
            doc = by_id[did]
            for unit in structural_units(doc, sources):
                if doc["appendix_number"] is not None:
                    continue
                for match in APPENDIX.finditer(unit["text"]):
                    number = int(match[1])
                    candidates = [d["document_id"] for d in by_id.values()
                                  if d["appendix_number"] == number
                                  and family(d["source"]) == family(doc["source"])]
                    link = {"unit_id": unit["id"], "number": number,
                            "candidate_document_ids": candidates,
                            "identity_status": "candidate" if len(candidates) == 1
                            else "ambiguous" if candidates else "unresolved"}
                    link["id"] = "ref_" + value_hash(link)[:12]
                    if link not in links:
                        links.append(link)
                    if len(candidates) == 1:
                        selected.add(candidates[0])
            processed.add(did)
    sources = list({s["source_id"]: s for s in sources}.values())
    units = [u for did in sorted(selected) for u in structural_units(by_id[did], sources)]
    if sum(len(u["text"]) for u in units) > settings.procedure_max_source_chars:
        raise ValueError("procedure_source_window_limit")
    intent = initial.get("intent", {})
    bundle = {"version": 3, "publication_id": initial["publication_id"],
              "question": initial["original_query"],
              "resolved_task": {key: intent[key] for key in (
                  "scope", "task", "content_request", "content_kind", "content_requirements",
                  "requirements", "user_facts", "output_format", "constraint_evidence",
              ) if key in intent},
              "conversation_context": [
                  {k: message[k] for k in ("role", "content") if k in message}
                  for message in initial.get("conversation_context", [])
              ],
              "primary_document_ids": sorted(primary),
              "documents": [{k: by_id[d][k] for k in
                             ("document_id", "revision_id", "source", "appendix_number")}
                            for d in sorted(selected)],
              "units": units, "references": links, "read_receipts": receipts}
    # Run-specific receipts are observability, not the identity of immutable evidence.
    bundle["hash"] = value_hash({k: v for k, v in bundle.items() if k != "read_receipts"})
    return bundle, sources


def model_bundle(bundle):
    """Send original text once; keep hashes/coordinates in state for server validation."""
    documents = bundle["documents"]
    indices = {doc["document_id"]: i for i, doc in enumerate(documents)}
    return {"question": bundle["question"],
            "resolved_task": bundle.get("resolved_task", {}),
            "conversation_context": bundle["conversation_context"],
            "primary_document_ids": bundle["primary_document_ids"],
            "documents": documents, "references": bundle["references"],
            **({"reviewed_forms": {
                did: {"groups": form["groups"]} for did, form in bundle["reviewed_forms"].items()
            }} if bundle.get("reviewed_forms") else {}),
            "units": [{"id": u["id"], "document_index": indices[u["document_id"]],
                       "text": u["text"], "marker": u["marker"], "kind": u["kind"],
                       **({"column_headers": u["column_headers"]}
                          if "column_headers" in u else {})}
                      for u in bundle["units"]]}
