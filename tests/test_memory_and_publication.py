import uuid

import psycopg
import pytest
from psycopg.rows import dict_row
from test_chat_contract import ReplyModel, client_for, model_reply, payload
from test_sources import call

from goavisa.ingestion import publish
from goavisa.settings import get_settings


def test_memory_store_isolation_and_delete():
    owner, stranger = uuid.uuid4(), uuid.uuid4()
    save = ReplyModel(
        responses=[
            call("remember_preference", {"key": "project", "value": "Aurora"}),
            model_reply("Saved"),
        ]
    )
    with client_for(owner, save) as client:
        first = client.post("/api/v1/chat", json=payload("Remember my project"))
        assert first.status_code == 200

        async def verify():
            assert (
                await client.app.state.store.aget((str(owner), "preferences"), "project")
            ).value == {"value": "Aurora"}
            assert (
                await client.app.state.store.aget((str(stranger), "preferences"), "project") is None
            )

        client.portal.call(verify)
        client.delete(f"/api/v1/admin/conversations/{first.json()['conversation_id']}")
    delete = ReplyModel(
        responses=[call("forget_preference", {"key": "project"}), model_reply("Deleted")]
    )
    with client_for(owner, delete) as client:
        response = client.post("/api/v1/chat", json=payload("Forget project"))
        assert response.status_code == 200

        async def verify_deleted():
            assert await client.app.state.store.asearch((str(owner), "preferences")) == []

        client.portal.call(verify_deleted)
        client.delete(f"/api/v1/admin/conversations/{response.json()['conversation_id']}")


def test_failed_index_publication_preserves_active_pointer(monkeypatch):
    owner, previous = uuid.uuid4(), uuid.uuid4()
    settings = get_settings().model_copy(update={"local_user_id": owner})
    with psycopg.connect(
        settings.database_url.get_secret_value(), autocommit=True, row_factory=dict_row
    ) as conn:
        conn.execute(
            "INSERT INTO corpus_publications(id,user_id,collection,state,active) "
            "VALUES(%s,%s,%s,'ready',true)",
            (previous, owner, "test_previous_" + previous.hex),
        )

        def fail(*args, **kwargs):
            raise ConnectionError("Injected Qdrant failure")

        monkeypatch.setattr("goavisa.ingestion.QdrantClient.create_collection", fail)
        try:
            with pytest.raises(ConnectionError):
                publish(conn, settings, {})
            assert (
                conn.execute(
                    "SELECT id FROM corpus_publications WHERE user_id=%s AND active", (owner,)
                ).fetchone()["id"]
                == previous
            )
            assert (
                conn.execute(
                    "SELECT count(*) AS n FROM corpus_publications "
                    "WHERE user_id=%s AND state='failed'",
                    (owner,),
                ).fetchone()["n"]
                == 1
            )
        finally:
            conn.execute("DELETE FROM corpus_publications WHERE user_id=%s", (owner,))
