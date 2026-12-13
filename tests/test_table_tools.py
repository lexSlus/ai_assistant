"""Real MCP/Postgres ranking: filter before limit, ties, blanks and owner boundaries."""

import json
import uuid

import psycopg
import pytest
from psycopg.types.json import Jsonb

from goavisa.document_tools import toolbox_client
from goavisa.settings import get_settings


@pytest.fixture
def table_scope():
    owner, publication, document, revision, table = [uuid.uuid4() for _ in range(5)]
    with psycopg.connect(get_settings().database_url.get_secret_value()) as conn:
        conn.execute(
            "INSERT INTO source_documents(id,user_id,source) VALUES(%s,%s,%s)",
            (document, owner, "Synthetic ranking fixture"),
        )
        conn.execute(
            "INSERT INTO source_revisions(id,document_id,sha256,object_key,object_version,"
            "media_type,pipeline_version,docling_json) VALUES(%s,%s,'fixture','unused',"
            "'unused','test','test','{}')",
            (revision, document),
        )
        conn.execute(
            "INSERT INTO corpus_publications(id,user_id,collection,state) VALUES(%s,%s,%s,'ready')",
            (publication, owner, f"fixture_{publication.hex}"),
        )
        conn.execute("INSERT INTO corpus_members VALUES(%s,%s)", (publication, revision))
        conn.execute(
            "INSERT INTO source_tables VALUES(%s,%s,'#/tables/0',18,3,'{}')", (table, revision)
        )
        values = [9999, *range(1001, 1014), 41, 41, 0, None]
        for row, number in enumerate(values):
            source = str(uuid.uuid4())
            label = "Group:" if row == 14 else f"Row {row}"
            cells = [label, "" if number is None else str(number), "5000"]
            conn.execute(
                "INSERT INTO source_chunks VALUES(%s,%s,%s,'table_row','test','test','[]','[]',1)",
                (source, revision, row),
            )
            conn.execute(
                "INSERT INTO source_table_rows VALUES(%s,%s,%s,%s,%s,%s)",
                (table, row, label, Jsonb(cells), source, row == 0),
            )
            for column, raw, numeric in [(1, cells[1], number), (2, "5000", 5000)]:
                conn.execute(
                    "INSERT INTO source_numeric_cells VALUES(%s,%s,%s,%s,%s)",
                    (table, row, column, raw, numeric),
                )
    client = toolbox_client(get_settings())
    try:
        tools = {
            t.name: t
            for t in client.load_toolset(
                bound_params={"owner_id": str(owner), "publication_id": str(publication)}
            )
        }
        yield owner, publication, table, client, tools
    finally:
        client.close()
        with psycopg.connect(get_settings().database_url.get_secret_value()) as conn:
            conn.execute("DELETE FROM source_numeric_cells WHERE table_id=%s", (table,))
            conn.execute("DELETE FROM source_table_rows WHERE table_id=%s", (table,))
            conn.execute("DELETE FROM source_tables WHERE id=%s", (table,))
            conn.execute("DELETE FROM source_chunks WHERE revision_id=%s", (revision,))
            conn.execute("DELETE FROM corpus_members WHERE publication_id=%s", (publication,))
            conn.execute("DELETE FROM corpus_publications WHERE id=%s", (publication,))
            conn.execute("DELETE FROM source_revisions WHERE id=%s", (revision,))
            conn.execute("DELETE FROM source_documents WHERE id=%s", (document,))


def test_ranking_excludes_before_limiting_and_keeps_data_ties_zero(table_scope):
    _, _, table, _, tools = table_scope
    args = {"table_id": str(table), "column_index": 1, "first_row": 0, "last_row": 17}
    unfiltered = json.loads(tools["rank_table_column"].invoke(args))
    assert unfiltered["numeric_candidates"] == 16
    assert unfiltered["has_more"] and len(unfiltered["entries"]) == 12
    filtered = json.loads(
        tools["rank_table_column"].invoke({**args, "excluded_rows": list(range(1, 14))})
    )
    assert filtered["numeric_candidates"] == 3 and not filtered["has_more"]
    assert [(r["row_index"], r["numeric_value"], r["rank"]) for r in filtered["entries"]] == [
        (14, 41, 1),
        (15, 41, 1),
        (16, 0, 2),
    ]
    assert [r["row_index"] for r in filtered["context_rows"]] == list(range(2, 15))
    assert filtered["context_rows"][-1]["source_id"] == filtered["entries"][0]["source_id"]
    assert all(r["label"] and r["source_id"] for r in filtered["context_rows"])
    across = json.loads(
        tools["rank_table_row"].invoke(
            {
                "table_id": str(table),
                "row_index": 14,
                "first_column": 1,
                "last_column": 2,
                "excluded_columns": [2],
            }
        )
    )
    assert across["numeric_candidates"] == 1
    assert across["entries"][0]["numeric_value"] == 41


def test_ranking_blank_and_other_owner_return_explicit_empty(table_scope):
    _, publication, table, client, tools = table_scope
    args = {"table_id": str(table), "column_index": 1, "first_row": 17, "last_row": 17}
    empty = json.loads(tools["rank_table_column"].invoke(args))
    assert empty == {"numeric_candidates": 0, "has_more": False, "entries": [], "context_rows": []}
    stranger = client.load_tool(
        "rank_table_column",
        bound_params={
            "owner_id": str(uuid.uuid4()),
            "publication_id": str(publication),
        },
    )
    assert json.loads(stranger.invoke({**args, "first_row": 0})) == empty
