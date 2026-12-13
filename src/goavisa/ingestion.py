"""Persist immutable Docling revisions; publish a ready Qdrant collection atomically."""

from __future__ import annotations

import uuid
from pathlib import Path

import psycopg
from langchain_core.documents import Document
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from qdrant_client import QdrantClient, models

from goavisa.documents import parse_document
from goavisa.files import initialize_bucket, save_original
from goavisa.retrieval import vector_store
from goavisa.settings import Settings

DOCX_MEDIA = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def persist_revision(conn, parsed: dict, original: dict, settings: Settings, metadata: dict):
    with conn.transaction():
        conn.execute(
            "INSERT INTO source_documents(id,user_id,source,doc_type,language,access_level,"
            "department) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(id) DO NOTHING",
            (
                parsed["document_id"],
                settings.local_user_id,
                parsed["source"],
                metadata.get("doc_type", "general"),
                metadata.get("language", "uk"),
                metadata.get("access_level", "internal"),
                metadata.get("department", "general"),
            ),
        )
        if conn.execute(
            "SELECT id FROM source_revisions WHERE id=%s", (parsed["revision_id"],)
        ).fetchone():
            return
        conn.execute(
            "INSERT INTO source_revisions(id,document_id,sha256,object_key,object_version,"
            "media_type,pipeline_version,docling_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                parsed["revision_id"],
                parsed["document_id"],
                original["sha256"],
                original["object_key"],
                original["object_version"],
                DOCX_MEDIA,
                parsed["pipeline_version"],
                Jsonb(parsed["docling_json"]),
            ),
        )
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO source_chunks(id,revision_id,sequence,kind,text,context_text,"
                "headings,item_refs,token_count) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                [
                    (
                        c["id"],
                        parsed["revision_id"],
                        c["sequence"],
                        c["kind"],
                        c["text"],
                        c["context_text"],
                        Jsonb(c["headings"]),
                        Jsonb(c["item_refs"]),
                        c["token_count"],
                    )
                    for c in parsed["chunks"]
                ],
            )
            for table in parsed["tables"]:
                cursor.execute(
                    "INSERT INTO source_tables(id,revision_id,item_ref,row_count,column_count,"
                    "headers) VALUES (%s,%s,%s,%s,%s,%s)",
                    (
                        table["id"],
                        parsed["revision_id"],
                        table["item_ref"],
                        table["row_count"],
                        table["column_count"],
                        Jsonb(table["headers"]),
                    ),
                )
                cursor.executemany(
                    "INSERT INTO source_table_rows(table_id,row_index,label,cells,source_id,"
                    "is_header) VALUES (%s,%s,%s,%s,%s,%s)",
                    [
                        (
                            table["id"],
                            r["row_index"],
                            r["label"],
                            Jsonb(r["cells"]),
                            r["source_id"],
                            r["is_header"],
                        )
                        for r in table["rows"]
                    ],
                )
                cursor.executemany(
                    "INSERT INTO source_numeric_cells(table_id,row_index,column_index,raw_value,"
                    "numeric_value) VALUES (%s,%s,%s,%s,%s)",
                    [
                        (table["id"], r["row_index"], col, raw, r["numeric"][col])
                        for r in table["rows"]
                        for col, raw in enumerate(r["cells"])
                    ],
                )


def publish(conn, settings: Settings, replacements: dict, remove_source: str | None = None):
    # This owner lock serializes corpus writers. Chat readers keep their prior immutable
    # publication while parsing/indexing proceeds; only the final SQL pointer changes.
    owner = str(settings.local_user_id)
    conn.execute("SELECT pg_advisory_lock(hashtextextended(%s,1))", (owner,))
    publication_id = uuid.uuid4()
    collection = f"goavisa_{publication_id.hex}"
    client = QdrantClient(url=settings.qdrant_url, timeout=120)
    try:
        prior = conn.execute(
            "SELECT collection FROM corpus_publications WHERE user_id=%s AND active",
            (settings.local_user_id,),
        ).fetchone()
        old = conn.execute(
            "SELECT d.source,r.id FROM corpus_publications p JOIN corpus_members m ON "
            "m.publication_id=p.id JOIN source_revisions r ON r.id=m.revision_id "
            "JOIN source_documents d ON d.id=r.document_id WHERE p.user_id=%s AND p.active",
            (settings.local_user_id,),
        ).fetchall()
        members = {row["source"]: row["id"] for row in old}
        members.update(replacements)
        if remove_source is not None:
            if remove_source not in members:
                raise ValueError("document_not_found")
            members.pop(remove_source)
        with conn.transaction():
            conn.execute(
                "INSERT INTO corpus_publications(id,user_id,collection,state) "
                "VALUES (%s,%s,%s,'building')",
                (publication_id, settings.local_user_id, collection),
            )
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO corpus_members(publication_id,revision_id) VALUES (%s,%s)",
                    [(publication_id, value) for value in members.values()],
                )
        client.create_collection(
            collection,
            vectors_config={
                "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        client.create_payload_index(
            collection, "metadata.document_id", models.PayloadSchemaType.KEYWORD
        )
        rows = conn.execute(
            "SELECT c.*,r.document_id,r.sha256,d.source FROM source_chunks c JOIN "
            "source_revisions r ON r.id=c.revision_id JOIN source_documents d ON "
            "d.id=r.document_id JOIN corpus_members m ON m.revision_id=r.id "
            "WHERE m.publication_id=%s AND c.kind='text' ORDER BY d.source,c.sequence",
            (publication_id,),
        ).fetchall()
        if rows:
            store = vector_store(settings, collection)
            for start in range(0, len(rows), 32):
                batch = rows[start : start + 32]
                documents = [
                    Document(
                        page_content=row["context_text"],
                        metadata={
                            "source_id": row["id"],
                            "revision_id": str(row["revision_id"]),
                            "document_id": str(row["document_id"]),
                            "source": row["source"],
                            "sequence": row["sequence"],
                            "headings": row["headings"],
                            "item_refs": row["item_refs"],
                            "sha256": row["sha256"],
                        },
                    )
                    for row in batch
                ]
                # Immutable chunk IDs include parser/model revision. Reuse their existing
                # vectors with Qdrant's public API; only new chunks need model inference.
                existing = (
                    client.retrieve(
                        prior["collection"],
                        ids=[row["id"] for row in batch],
                        with_vectors=True,
                        with_payload=True,
                    )
                    if prior
                    else []
                )
                if existing:
                    client.upsert(
                        collection,
                        points=[
                            models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                            for p in existing
                        ],
                        wait=True,
                    )
                reused = {str(p.id) for p in existing}
                new_documents = [d for d in documents if d.metadata["source_id"] not in reused]
                if new_documents:
                    store.add_documents(
                        new_documents, ids=[d.metadata["source_id"] for d in new_documents]
                    )
                print(f"INDEX {min(start + 32, len(rows))}/{len(rows)}", flush=True)
        if client.count(collection, exact=True).count != len(rows):
            raise RuntimeError("index_document_count_mismatch")
        with conn.transaction():
            conn.execute(
                "UPDATE corpus_publications SET active=false WHERE user_id=%s AND active",
                (settings.local_user_id,),
            )
            conn.execute(
                "UPDATE corpus_publications SET state='ready',active=true WHERE id=%s",
                (publication_id,),
            )
        return {
            "publication_id": str(publication_id),
            "documents": len(members),
            "chunks": len(rows),
        }
    except Exception:
        conn.execute(
            "UPDATE corpus_publications SET state='failed' WHERE id=%s AND NOT active",
            (publication_id,),
        )
        raise
    finally:
        client.close()
        conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s,1))", (owner,))


def ingest_paths(settings: Settings, paths: list[tuple[Path, str]], metadata: dict | None = None):
    initialize_bucket(settings)
    replacements = {}
    with psycopg.connect(
        settings.database_url.get_secret_value(), autocommit=True, row_factory=dict_row
    ) as conn:
        for path, source in paths:
            parsed = parse_document(path, source, settings)
            original = save_original(settings, path.read_bytes(), DOCX_MEDIA)
            persist_revision(conn, parsed, original, settings, metadata or {})
            replacements[source] = parsed["revision_id"]
            print(f"PARSED {source}: {len(parsed['chunks'])} records", flush=True)
        return publish(conn, settings, replacements)
