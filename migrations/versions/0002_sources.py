"""Versioned source records and immutable corpus publications."""

from alembic import op

revision = "0002_sources"
down_revision = "0001_chat"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE source_documents (
            id uuid PRIMARY KEY, user_id uuid NOT NULL, source text NOT NULL,
            doc_type text NOT NULL DEFAULT 'general', language text NOT NULL DEFAULT 'uk',
            access_level text NOT NULL DEFAULT 'internal',
            department text NOT NULL DEFAULT 'general',
            created_at timestamptz NOT NULL DEFAULT now(), UNIQUE(user_id,source)
        );
        CREATE TABLE source_revisions (
            id uuid PRIMARY KEY, document_id uuid NOT NULL REFERENCES source_documents(id),
            sha256 text NOT NULL, object_key text NOT NULL, object_version text NOT NULL,
            media_type text NOT NULL, pipeline_version text NOT NULL,
            effective_status text NOT NULL DEFAULT 'unknown',
            docling_json jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE(document_id,sha256,pipeline_version)
        );
        CREATE TABLE source_chunks (
            id text PRIMARY KEY, revision_id uuid NOT NULL REFERENCES source_revisions(id),
            sequence integer NOT NULL, kind text NOT NULL DEFAULT 'text',
            text text NOT NULL, context_text text NOT NULL, headings jsonb NOT NULL,
            item_refs jsonb NOT NULL, token_count integer NOT NULL,
            UNIQUE(revision_id,kind,sequence)
        );
        CREATE INDEX source_chunks_revision ON source_chunks(revision_id,sequence);
        CREATE TABLE source_tables (
            id uuid PRIMARY KEY, revision_id uuid NOT NULL REFERENCES source_revisions(id),
            item_ref text NOT NULL, row_count integer NOT NULL, column_count integer NOT NULL,
            headers jsonb NOT NULL, UNIQUE(revision_id,item_ref)
        );
        CREATE TABLE source_table_rows (
            table_id uuid NOT NULL REFERENCES source_tables(id), row_index integer NOT NULL,
            label text NOT NULL, cells jsonb NOT NULL,
            source_id text NOT NULL REFERENCES source_chunks(id),
            is_header boolean NOT NULL DEFAULT false, PRIMARY KEY(table_id,row_index)
        );
        CREATE TABLE source_numeric_cells (
            table_id uuid NOT NULL, row_index integer NOT NULL, column_index integer NOT NULL,
            raw_value text NOT NULL, numeric_value numeric,
            PRIMARY KEY(table_id,row_index,column_index),
            FOREIGN KEY(table_id,row_index) REFERENCES source_table_rows(table_id,row_index)
        );
        CREATE TABLE corpus_publications (
            id uuid PRIMARY KEY, user_id uuid NOT NULL, collection text NOT NULL UNIQUE,
            state text NOT NULL CHECK(state IN ('building','ready','failed')),
            active boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(),
            CHECK(NOT active OR state='ready')
        );
        CREATE UNIQUE INDEX corpus_one_active ON corpus_publications(user_id) WHERE active;
        CREATE TABLE corpus_members (
            publication_id uuid NOT NULL REFERENCES corpus_publications(id),
            revision_id uuid NOT NULL REFERENCES source_revisions(id),
            PRIMARY KEY(publication_id,revision_id)
        );
        ALTER TABLE app_requests ADD COLUMN publication_id uuid REFERENCES corpus_publications(id);
    """)


def downgrade():
    op.execute("ALTER TABLE app_requests DROP COLUMN publication_id")
    op.execute("""DROP TABLE corpus_members,corpus_publications,source_numeric_cells,
        source_table_rows,source_tables,source_chunks,source_revisions,source_documents""")
