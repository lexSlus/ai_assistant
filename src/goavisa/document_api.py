"""Compatibility endpoints for the existing Tauri document and file screens."""

import asyncio
import uuid
from pathlib import PurePosixPath
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import Response

from goavisa.files import read_original, save_original

router = APIRouter()
MAX_UPLOAD = 20 * 1024 * 1024
DOCX_MEDIA = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@router.get("/api/v1/admin/documents")
async def list_documents(request: Request):
    app = request.app
    async with app.state.pool.connection() as conn:
        documents = await (
            await conn.execute(
                "SELECT d.id,d.source,d.doc_type,d.language,d.access_level,d.department,"
                "r.created_at AS uploaded_at,r.sha256 AS source_sha256,"
                "(SELECT count(*) FROM source_chunks c WHERE c.revision_id=r.id "
                "AND c.kind='text') AS chunks_count FROM source_documents d "
                "JOIN source_revisions r ON r.document_id=d.id "
                "JOIN corpus_members m ON m.revision_id=r.id "
                "JOIN corpus_publications p ON p.id=m.publication_id "
                "WHERE p.user_id=%s AND p.active ORDER BY d.source",
                (app.state.settings.local_user_id,),
            )
        ).fetchall()
    return {"documents": documents}


async def job_result(job):
    from celery.exceptions import TimeoutError as JobTimeout

    try:
        return await asyncio.to_thread(job.get, timeout=180, interval=0.5)
    except JobTimeout:
        raise HTTPException(
            504, {"reason": "document_job_still_processing", "task_id": job.id}
        ) from None
    except Exception:
        raise HTTPException(503, "document_job_failed") from None


@router.post("/api/v1/admin/documents")
async def upload_document(
    request: Request,
    file: UploadFile,
    doc_type: str = "general",
    language: str = "uk",
    access_level: str = "internal",
    department: str = "general",
):
    from goavisa.jobs import ingest_document

    name = PurePosixPath((file.filename or "").replace("\\", "/")).name
    if not name or PurePosixPath(name).suffix.lower() != ".docx":
        raise HTTPException(415, "unsupported_document_format")
    content = await file.read(MAX_UPLOAD + 1)
    if not content or len(content) > MAX_UPLOAD:
        raise HTTPException(413, "document_size_limit")
    original = await asyncio.to_thread(
        save_original, request.app.state.settings, content, DOCX_MEDIA
    )
    job = await asyncio.to_thread(
        ingest_document.delay,
        original,
        name,
        {
            "doc_type": doc_type,
            "language": language,
            "access_level": access_level,
            "department": department,
        },
    )
    return await job_result(job)


@router.delete("/api/v1/admin/documents/{source:path}")
async def delete_document(request: Request, source: str):
    from goavisa.jobs import remove_document

    async with request.app.state.pool.connection() as conn:
        found = await (
            await conn.execute(
                "SELECT 1 FROM source_documents d JOIN source_revisions r ON r.document_id=d.id "
                "JOIN corpus_members m ON m.revision_id=r.id "
                "JOIN corpus_publications p ON p.id=m.publication_id "
                "WHERE p.active AND p.user_id=%s AND d.source=%s",
                (request.app.state.settings.local_user_id, source),
            )
        ).fetchone()
    if not found:
        raise HTTPException(404, "document_not_found")
    job = await asyncio.to_thread(remove_document.delay, source)
    result = await job_result(job)
    return {"deleted": True, "source": source, **result}


@router.get("/storage/docs/{revision_id}/{filename}")
async def download_document(
    request: Request,
    revision_id: uuid.UUID,
    filename: str,
    sha256: str | None = None,
    canonical_doc_id: uuid.UUID | None = None,
):
    settings = request.app.state.settings
    async with request.app.state.pool.connection() as conn:
        record = await (
            await conn.execute(
                "SELECT r.*,d.source FROM source_revisions r JOIN source_documents d "
                "ON d.id=r.document_id WHERE r.id=%s AND d.user_id=%s AND EXISTS "
                "(SELECT 1 FROM corpus_members m "
                "JOIN corpus_publications p ON p.id=m.publication_id "
                "WHERE m.revision_id=r.id AND p.state='ready')",
                (revision_id, settings.local_user_id),
            )
        ).fetchone()
    if (
        not record
        or filename != record["source"].rsplit("/", 1)[-1]
        or (sha256 and sha256 != record["sha256"])
        or (canonical_doc_id and canonical_doc_id != record["document_id"])
    ):
        raise HTTPException(404, "document_revision_not_found")
    content = await asyncio.to_thread(
        read_original,
        settings,
        key=record["object_key"],
        version=record["object_version"],
        sha256=record["sha256"],
    )
    return Response(
        content,
        media_type=record["media_type"],
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
            "ETag": f'"{record["sha256"]}"',
            "Cache-Control": "private, immutable, max-age=86400",
        },
    )
