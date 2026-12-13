"""Idempotent local setup of the Toolbox read-only role; never prints secrets."""

import secrets

import psycopg
from dotenv import dotenv_values, set_key
from psycopg import sql

from goavisa.settings import ROOT, get_settings

settings = get_settings()
values = dotenv_values(ROOT / ".env")
password = values.get("GOAVISA_READER_PASSWORD") or secrets.token_urlsafe(32)
set_key(ROOT / ".env", "GOAVISA_READER_PASSWORD", password)
with psycopg.connect(settings.database_url.get_secret_value(), autocommit=True) as conn:
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='goavisa_reader'").fetchone():
        conn.execute("CREATE ROLE goavisa_reader LOGIN")
    conn.execute(sql.SQL("ALTER ROLE goavisa_reader PASSWORD {}").format(sql.Literal(password)))
    conn.execute("ALTER ROLE goavisa_reader SET default_transaction_read_only=on")
    conn.execute("GRANT CONNECT ON DATABASE goavisa TO goavisa_reader")
    conn.execute("GRANT USAGE ON SCHEMA public TO goavisa_reader")
    conn.execute(
        "GRANT SELECT ON source_documents,source_revisions,source_chunks,source_tables,"
        "source_table_rows,source_numeric_cells,corpus_publications,corpus_members,"
        "app_conversations,app_messages TO goavisa_reader"
    )
print("Toolbox reader role ready")
