"""Export verified answer content with existing document libraries and a LangChain tool."""

import asyncio
import io
import uuid
from typing import Literal
from urllib.parse import quote

from bs4 import BeautifulSoup
from docx import Document
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from htmldocx import HtmlToDocx
from langchain.tools import tool
from markdown_it import MarkdownIt
from openpyxl import Workbook, load_workbook

from goavisa.files import read_original, save_original

router = APIRouter()
MEDIA = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


class ArtifactDeliveryError(RuntimeError):
    """Content passed review but its file could not be produced or persisted."""


def validate_export(content, format, html):
    """Reopen with the format library and compare table cells, including empty ones."""
    soup = BeautifulSoup(html, "html.parser")
    expected = [
        [
            [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
            for row in table.find_all("tr")
        ]
        for table in soup.find_all("table")
    ]
    if format == "xlsx":
        book = load_workbook(io.BytesIO(content), data_only=False)
        actual = [
            [["" if c.value is None else str(c.value) for c in row] for row in sheet]
            for sheet in book.worksheets if sheet.title.startswith("Таблиця ")
        ]
        book.close()
    else:
        document = Document(io.BytesIO(content))
        actual = [[[cell.text for cell in row.cells] for row in table.rows]
                  for table in document.tables]
    # HTML line breaks can become newlines in Word. Whitespace has no cell semantics.
    normalize = lambda tables: [  # noqa: E731
        [[" ".join(cell.split()) for cell in row] for row in table] for table in tables
    ]
    if normalize(actual) != normalize(expected):
        raise ArtifactDeliveryError("export_table_content_mismatch")


@tool(response_format="content_and_artifact")
def export_answer(markdown: str, format: Literal["docx", "xlsx"]):
    """Render already verified Markdown as DOCX or XLSX; never generate or alter its facts.

    Called by the delivery stage after source review, with the complete verified answer.
    """
    html = MarkdownIt("commonmark", {"html": False}).enable("table").render(markdown)
    stream = io.BytesIO()
    if format == "docx":
        parser = HtmlToDocx()
        parser.options["images"] = False
        parser.table_style = "Table Grid"
        parser.parse_html_string(html).save(stream)
    else:
        soup = BeautifulSoup(html, "html.parser")
        workbook = Workbook()
        notes = workbook.active
        notes.title = "Примітки"
        for number, table in enumerate(soup.find_all("table"), 1):
            sheet = workbook.create_sheet(f"Таблиця {number}")
            for row in table.find_all("tr"):
                values = [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
                sheet.append(values)
                for cell in sheet[sheet.max_row]:
                    # User/document strings must not become spreadsheet formulas.
                    if cell.data_type == "f":
                        cell.data_type = "s"
            sheet.freeze_panes = "A2"
            table.decompose()
        for line in soup.get_text("\n", strip=True).splitlines():
            notes.append([line])
            if notes.cell(notes.max_row, 1).data_type == "f":
                notes.cell(notes.max_row, 1).data_type = "s"
        if len(workbook.worksheets) > 1:
            workbook.active = 1
        workbook.save(stream)
    content = stream.getvalue()
    validate_export(content, format, html)
    return "Verified answer exported.", {"content": content, "media_type": MEDIA[format]}


async def prepare_artifact(settings, response, format):
    content = response.answer
    if response.citations:
        content += "\n\nДжерела:\n\n" + "\n\n".join(
            f"[{c.index}] {c.source} (SHA-256: {c.source_sha256})" for c in response.citations
        )
    result = await export_answer.ainvoke(
        {
            "name": "export_answer",
            "type": "tool_call",
            "id": response.request_id,
            "args": {"markdown": content, "format": format},
        }
    )
    original = await asyncio.to_thread(
        save_original, settings, result.artifact["content"], result.artifact["media_type"]
    )
    artifact_id = uuid.uuid5(uuid.UUID(response.request_id), format)
    filename = f"Відповідь.{format}"
    return {
        "id": artifact_id,
        "filename": filename,
        "media_type": MEDIA[format],
        **original,
        "url": f"/storage/artifacts/{artifact_id}/{quote(filename)}",
    }


@router.get("/storage/artifacts/{artifact_id}/{filename}")
async def download_artifact(request: Request, artifact_id: uuid.UUID, filename: str):
    settings = request.app.state.settings
    async with request.app.state.pool.connection() as conn:
        record = await (
            await conn.execute(
                "SELECT a.* FROM app_artifacts a JOIN app_requests r ON r.user_id=a.user_id "
                "AND r.request_id=a.request_id WHERE a.id=%s AND a.user_id=%s "
                "AND a.filename=%s AND r.status='complete'",
                (artifact_id, settings.local_user_id, filename),
            )
        ).fetchone()
    if not record:
        raise HTTPException(404, "artifact_not_found")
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
            "Cache-Control": "private, max-age=86400",
        },
    )
