"""Celery owns document job execution and persistence through Redis."""

import tempfile
from pathlib import Path

import psycopg
from celery import Celery
from psycopg.rows import dict_row

from goavisa.settings import get_settings

settings = get_settings()
celery_app = Celery("goavisa", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    result_expires=86400,
)


@celery_app.task(name="goavisa.ingest_document")
def ingest_document(original: dict, source: str, metadata: dict):
    from goavisa.files import read_original
    from goavisa.ingestion import ingest_paths

    content = read_original(
        settings,
        key=original["object_key"],
        version=original["object_version"],
        sha256=original["sha256"],
    )
    with tempfile.TemporaryDirectory(prefix="goavisa-upload-") as temporary:
        path = Path(temporary) / Path(source).name
        path.write_bytes(content)
        result = ingest_paths(settings, [(path, source)], metadata)
    with psycopg.connect(settings.database_url.get_secret_value(), row_factory=dict_row) as conn:
        count = conn.execute(
            "SELECT count(*) AS n FROM source_chunks c JOIN corpus_members m "
            "ON m.revision_id=c.revision_id JOIN source_revisions r ON r.id=c.revision_id "
            "JOIN source_documents d ON d.id=r.document_id WHERE m.publication_id=%s "
            "AND d.source=%s AND c.kind='text'",
            (result["publication_id"], source),
        ).fetchone()["n"]
    return {**result, "source": source, "chunks_ingested": count}


@celery_app.task(name="goavisa.remove_document")
def remove_document(source: str):
    from goavisa.ingestion import publish

    with psycopg.connect(
        settings.database_url.get_secret_value(), autocommit=True, row_factory=dict_row
    ) as conn:
        return publish(conn, settings, {}, remove_source=source)
