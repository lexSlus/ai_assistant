"""Docling extraction and standard chunking, with application provenance metadata."""

from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from docling.chunking import HybridChunker
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.base import BaseSerializerProvider
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from langchain_docling import DoclingLoader
from transformers import AutoTokenizer

from goavisa.settings import Settings


class TableSerializerProvider(BaseSerializerProvider):
    """Select Docling's ready Markdown serializer, preserving corner/header cells."""

    def get_serializer(self, doc):
        return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())


@lru_cache(maxsize=2)
def chunker_for(model: str, revision: str, max_tokens: int):
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(model, revision=revision), max_tokens=max_tokens
    )
    return HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,
        always_emit_headings=True,
        serializer_provider=TableSerializerProvider(),
    )


def pipeline_version(settings: Settings) -> str:
    return (
        f"docling-{version('docling')};core-{version('docling-core')};"
        f"hybrid-{settings.chunk_tokens};{settings.embedding_model}@{settings.embedding_revision};"
        "emit-headings;markdown-tables;provenance-1"
    )


def parse_document(path: Path, source: str, settings: Settings) -> dict:
    if path.suffix.lower() != ".docx":
        raise ValueError("unsupported_document_format")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    document_id = uuid.uuid5(settings.local_user_id, source)
    revision_id = uuid.uuid5(document_id, digest + pipeline_version(settings))
    converter = DocumentConverter(allowed_formats=[InputFormat.DOCX, InputFormat.JSON_DOCLING])
    result = converter.convert(path)
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError("document_conversion_incomplete")
    doc = result.document
    chunker = chunker_for(
        settings.embedding_model, settings.embedding_revision, settings.chunk_tokens
    )
    # JSON_DOCLING is Docling's supported interchange format. Both the loader and
    # table records below consume this one conversion, including identical item refs.
    with tempfile.TemporaryDirectory(prefix="goavisa-docling-") as temporary:
        parsed_path = Path(temporary) / "document.json"
        doc.save_as_json(parsed_path)
        loaded = DoclingLoader(str(parsed_path), converter=converter, chunker=chunker).load()
    chunks = []
    for index, chunk in enumerate(loaded):
        meta = chunk.metadata["dl_meta"]
        chunks.append(
            {
                "id": str(uuid.uuid5(revision_id, f"text:{index}")),
                "sequence": index,
                "kind": "text",
                "text": chunk.page_content,
                "context_text": f"{source}\n{chunk.page_content}",
                "headings": meta.get("headings", []),
                "item_refs": [item["self_ref"] for item in meta["doc_items"]],
                "token_count": chunker.tokenizer.count_tokens(chunk.page_content),
            }
        )
    tables = []
    for table in doc.tables:
        table_id = uuid.uuid5(revision_id, table.self_ref)
        grid = table.data.grid
        rows = []
        for row_index, row in enumerate(grid):
            cells = [cell.text for cell in row]
            source_id = str(uuid.uuid5(table_id, f"row:{row_index}"))
            text = json.dumps(
                {"table": table.self_ref, "row": row_index, "cells": dict(enumerate(cells))},
                ensure_ascii=False,
            )
            chunks.append(
                {
                    "id": source_id,
                    "sequence": len(chunks),
                    "kind": "table_row",
                    "text": text,
                    "context_text": f"{source}\n{text}",
                    "headings": [],
                    "item_refs": [f"{table.self_ref}/row/{row_index}"],
                    "token_count": chunker.tokenizer.count_tokens(text),
                }
            )
            # No inference, fillna(0), or aggregation: pandas only parses exact numeric cells.
            numeric = pd.to_numeric(pd.Series(cells), errors="coerce")
            rows.append(
                {
                    "row_index": row_index,
                    "cells": cells,
                    "source_id": source_id,
                    "label": " | ".join(cells[:2]),
                    "is_header": all(cell.column_header for cell in row),
                    "numeric": [None if pd.isna(value) else float(value) for value in numeric],
                }
            )
        tables.append(
            {
                "id": table_id,
                "item_ref": table.self_ref,
                "row_count": table.data.num_rows,
                "column_count": table.data.num_cols,
                "headers": {
                    "declared": [r["cells"] for r in rows if r["is_header"]],
                    "top_rows": [r["cells"] for r in rows[:3]],
                    "note": "top_rows are raw coordinates, not inferred column names",
                },
                "rows": rows,
            }
        )
    if not chunks:
        raise ValueError("document_contains_no_text")
    return {
        "document_id": document_id,
        "revision_id": revision_id,
        "source": source,
        "sha256": digest,
        "pipeline_version": pipeline_version(settings),
        "docling_json": doc.model_dump(mode="json"),
        "chunks": chunks,
        "tables": tables,
    }
