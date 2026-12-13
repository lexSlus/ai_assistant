"""Source admission, exact original bytes, and corpus isolation through real services."""

import hashlib
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from langchain_core.messages import AIMessage
from psycopg.rows import dict_row
from test_chat_contract import ReplyModel, client_for, payload
from test_recovery import PausedModel

from goavisa.settings import get_settings


def source_fixture():
    settings = get_settings()
    with psycopg.connect(settings.database_url.get_secret_value(), row_factory=dict_row) as conn:
        return conn.execute(
            "SELECT c.id AS source_id,d.id AS document_id,d.source,r.sha256 "
            "FROM source_chunks c JOIN source_revisions r ON r.id=c.revision_id "
            "JOIN source_documents d ON d.id=r.document_id "
            "JOIN corpus_members m ON m.revision_id=r.id "
            "JOIN corpus_publications p ON p.id=m.publication_id "
            "WHERE p.active AND p.user_id=%s AND c.kind='text' AND c.sequence=0 LIMIT 1",
            (settings.local_user_id,),
        ).fetchone()


def call(name, args):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": "call_" + uuid.uuid4().hex}]
    )


def test_cited_source_is_read_and_download_matches_original_and_owner():
    source = source_fixture()
    owner = get_settings().local_user_id
    model = ReplyModel(
        responses=[
            call("read_document", {"document_id": str(source["document_id"]), "start_sequence": 0}),
            call(
                "AgentReply",
                {
                    "answer": f"A cited observation [{source['source_id']}]",
                    "source_ids": [source["source_id"]],
                },
            ),
        ]
    )
    with client_for(owner, model) as client:
        response = client.post("/api/v1/chat", json=payload())
        assert response.status_code == 200, response.text
        answer = response.json()
        assert answer["answer"] == "A cited observation [1]"
        citation = answer["citations"][0]
        # Tauri prefixes its configured server URL before opening a download.
        assert citation["file_url"].startswith("/storage/docs/")
        original = client.get(citation["file_url"])
        assert original.status_code == 200
        assert hashlib.sha256(original.content).hexdigest() == source["sha256"]
        assert (
            client.get(citation["file_url"].replace(source["sha256"], "0" * 64)).status_code == 404
        )
        client.delete(f"/api/v1/admin/conversations/{answer['conversation_id']}")
    with client_for(uuid.uuid4(), model) as stranger:
        assert stranger.get(citation["file_url"]).status_code == 404
        assert stranger.get("/api/v1/admin/documents").json() == {"documents": []}


def test_valid_source_id_cannot_be_cited_without_reading_it():
    source = source_fixture()
    owner = get_settings().local_user_id
    model = ReplyModel(
        responses=[
            call(
                "AgentReply",
                {
                    "answer": f"Unsupported [{source['source_id']}]",
                    "source_ids": [source["source_id"]],
                },
            )
        ]
    )
    with client_for(owner, model) as client:
        request = payload()
        response = client.post("/api/v1/chat", json=request)
        assert response.status_code == 502, response.text
        assert client.post("/api/v1/chat", json=request).status_code == 410
        with psycopg.connect(get_settings().database_url.get_secret_value()) as conn:
            cid = conn.execute(
                "SELECT conversation_id FROM app_requests WHERE user_id=%s AND request_id=%s",
                (owner, request["request_id"]),
            ).fetchone()[0]
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert [(m["role"], m["content"]) for m in history] == [("user", request["query"])]
        client.delete(f"/api/v1/admin/conversations/{cid}")


def test_table_citation_keeps_raw_value_headers_and_bounded_preceding_rows():
    settings = get_settings()
    with psycopg.connect(settings.database_url.get_secret_value(), row_factory=dict_row) as conn:
        row = conn.execute(
            "SELECT x.* FROM source_table_rows x JOIN source_tables t ON t.id=x.table_id "
            "JOIN corpus_members m ON m.revision_id=t.revision_id "
            "JOIN corpus_publications p ON p.id=m.publication_id "
            "WHERE p.user_id=%s AND p.active AND x.row_index>=12 LIMIT 1",
            (settings.local_user_id,),
        ).fetchone()
        expected = conn.execute(
            "SELECT row_index,cells FROM source_table_rows WHERE table_id=%s "
            "AND row_index BETWEEN %s AND %s ORDER BY row_index",
            (row["table_id"], row["row_index"] - 12, row["row_index"] - 1),
        ).fetchall()
    model = ReplyModel(
        responses=[
            call(
                "read_table_rows",
                {"table_id": str(row["table_id"]), "label": "", "start_row": row["row_index"]},
            ),
            call(
                "AgentReply",
                {"answer": f"Value [{row['source_id']}]", "source_ids": [row["source_id"]]},
            ),
        ]
    )
    with client_for(settings.local_user_id, model) as client:
        response = client.post("/api/v1/chat", json=payload())
        assert response.status_code == 200, response.text
        citation = response.json()["citations"][0]
        excerpt = json.loads(citation["text"])
        assert excerpt["selected_row"]["row"] == row["row_index"]
        assert list(excerpt["selected_row"]["cells"].values()) == row["cells"]
        assert excerpt["preceding_rows"] == expected
        assert excerpt["column_context"]["top_rows"]
        assert citation["excerpt_sha256"] == hashlib.sha256(citation["text"].encode()).hexdigest()
        original = client.get(citation["file_url"])
        assert original.status_code == 200
        assert hashlib.sha256(original.content).hexdigest() == citation["source_sha256"]
        cid = response.json()["conversation_id"]
        history = client.get(f"/api/v1/chat/conversations/{cid}/messages").json()
        assert history[-1]["citations"] == response.json()["citations"]
        client.delete(f"/api/v1/admin/conversations/{cid}")


def test_active_publication_change_does_not_change_inflight_sources():
    source = source_fixture()
    settings = get_settings()
    model = PausedModel(
        responses=[
            call("read_document", {"document_id": str(source["document_id"]), "start_sequence": 0}),
            call(
                "AgentReply",
                {"answer": f"Pinned [{source['source_id']}]", "source_ids": [source["source_id"]]},
            ),
        ]
    )
    with psycopg.connect(settings.database_url.get_secret_value(), autocommit=True) as conn:
        conn.execute(
            "SELECT pg_advisory_lock(hashtextextended(%s,1))", (str(settings.local_user_id),)
        )
        current = conn.execute(
            "SELECT id FROM corpus_publications WHERE user_id=%s AND active",
            (settings.local_user_id,),
        ).fetchone()[0]
        prior = conn.execute(
            "SELECT p.id FROM corpus_publications p WHERE p.user_id=%s AND p.state='ready' "
            "AND NOT p.active AND NOT EXISTS (SELECT 1 FROM corpus_members m "
            "JOIN source_chunks c ON c.revision_id=m.revision_id "
            "WHERE m.publication_id=p.id AND c.id=%s) LIMIT 1",
            (settings.local_user_id, source["source_id"]),
        ).fetchone()
        if not prior:
            pytest.skip("Requires two different corpus pipeline revisions")
        try:
            with (
                client_for(settings.local_user_id, model) as client,
                ThreadPoolExecutor() as executor,
            ):
                running = executor.submit(client.post, "/api/v1/chat", json=payload())
                assert model._entered.wait(15)
                try:
                    with conn.transaction():
                        conn.execute(
                            "UPDATE corpus_publications SET active=false WHERE id=%s", (current,)
                        )
                        conn.execute(
                            "UPDATE corpus_publications SET active=true WHERE id=%s", (prior[0],)
                        )
                finally:
                    model._release.set()
                response = running.result(timeout=15)
                assert response.status_code == 200, response.text
                assert response.json()["answer"] == "Pinned [1]"
                citation = response.json()["citations"][0]
                assert citation["source_sha256"] == source["sha256"]
                client.delete(f"/api/v1/admin/conversations/{response.json()['conversation_id']}")
        finally:
            model._release.set()
            with conn.transaction():
                conn.execute("UPDATE corpus_publications SET active=false WHERE id=%s", (prior[0],))
                conn.execute("UPDATE corpus_publications SET active=true WHERE id=%s", (current,))
            conn.execute(
                "SELECT pg_advisory_unlock(hashtextextended(%s,1))", (str(settings.local_user_id),)
            )
