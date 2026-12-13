"""Complete original reads using the existing authorized MCP reader and LangChain batching."""

import json
from typing import Annotated

from langchain.tools import tool
from langchain_core.runnables import RunnableLambda
from langchain_core.stores import InMemoryStore
from pydantic import Field

from goavisa.source_context import source_body


def document_coverage(rows, document_id=None, *, total_chunks=None, revision_id=None):
    """One completeness contract for readers, preparation, cache and publication checks."""
    document_ids = {row.get("document_id") for row in rows}
    document_id = document_id or (next(iter(document_ids)) if len(document_ids) == 1 else None)
    totals = {row["total_chunks"] for row in rows if row.get("total_chunks") is not None}
    if total_chunks is not None:
        totals.add(total_chunks)
    valid_totals = all(type(n) is int and n > 0 for n in totals)
    total = next(iter(totals)) if len(totals) == 1 and valid_totals else None
    revisions = {row["revision_id"] for row in rows if row.get("revision_id")}
    if revision_id:
        revisions.add(revision_id)
    sequences, identities, excerpts = set(), {}, {}
    conflict = (not valid_totals or len(totals) > 1 or len(revisions) > 1
                or document_ids != {document_id} or not document_id)
    for row in rows:
        seq, sid = row.get("sequence"), row.get("source_id")
        if (type(seq) is not int or seq < 0 or (total is not None and seq >= total)
                or not isinstance(sid, str) or not sid or not isinstance(row.get("text"), str)):
            conflict = True
            continue
        sequences.add(seq)
        identity = (sid, source_body(row))
        if ((seq in excerpts and excerpts[seq] != identity)
                or (sid in identities and identities[sid] != seq)):
            conflict = True
        excerpts[seq], identities[sid] = identity, seq
    ranges = []
    for seq in sorted(sequences):
        if ranges and seq == ranges[-1][1] + 1:
            ranges[-1][1] = seq
        else:
            ranges.append([seq, seq])
    return {"document_id": document_id, "source": rows[0].get("source") if rows else None,
            "total_chunks": total, "read_ranges": ranges,
            "complete": bool(rows) and total is not None and len(sequences) == total
                        and not conflict,
            "conflicting_metadata": bool(conflict)}


async def read_complete_document(reader, document_id):
    rows = []
    start_sequence = 0
    # Preserve the existing bounded reader. Repeated rows cannot advance coverage.
    for _ in range(64):
        page = await reader.ainvoke({"document_id": document_id, "start_sequence": start_sequence})
        page = json.loads(page) if isinstance(page, str) else page
        page = [page] if isinstance(page, dict) else page
        if not page:
            break
        before = len(rows)
        rows.extend(row for row in page if row not in rows)
        coverage = document_coverage(rows, document_id)
        if (coverage["complete"] or coverage["conflicting_metadata"]
                or len(rows) == before or len(rows) >= 64 or coverage["total_chunks"] is None):
            break
        sequences = {row["sequence"] for row in rows}
        # Request the first gap rather than skipping it because a later row was returned.
        start_sequence = next(i for i in range(len(sequences) + 1) if i not in sequences)
    return {
        **document_coverage(rows, document_id),
        "chunks": rows,
    }


def complete_document_tool(reader, retrieval):
    # Request-scoped store: immutable, authorized originals, never another user's results.
    store = InMemoryStore()
    aliases = {}
    for entry in retrieval.get("catalog_window", []):
        aliases[entry["document_id"]] = entry["document_id"]
        aliases[entry["source"].casefold()] = entry["document_id"]
    for parent in retrieval.get("parent_reads", []):
        rows = [r for r in retrieval["matches"] if r["document_id"] == parent["document_id"]]
        if document_coverage(rows, parent["document_id"])["complete"]:
            store.mset([(parent["document_id"], rows)])

    async def read_one(document_id):
        cached = store.mget([document_id])[0]
        if cached is not None:
            return cached
        result = await read_complete_document(reader, document_id)
        if result["complete"]:
            store.mset([(document_id, result["chunks"])])
        return result["chunks"]

    @tool
    async def read_documents(
        document_paths: Annotated[list[str], Field(min_length=1, max_length=8)],
    ) -> str:
        """Read referenced original documents/forms completely in one batched request.

        Provide exact paths from available_files. Pagination is automatic. Batch ALL forms
        needed for the assigned task together; no follow-up model calls for page offsets.
        Reuse initial sources. Do not request files for other procedures.
        Results retain total_chunks/sequence; partial large documents remain identifiable.
        """
        if any(path.casefold() not in aliases for path in document_paths):
            raise ValueError("Use exact document paths or IDs from the authorized catalog")
        ids = list(dict.fromkeys(aliases[path.casefold()] for path in document_paths))
        pages = await RunnableLambda(read_one).abatch(ids, config={"max_concurrency": 3})
        return json.dumps([row for page in pages for row in page], ensure_ascii=False)

    return read_documents
