"""Client-visible conversations and idempotency around framework checkpoints."""

from alembic import op

revision = "0001_chat"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE app_conversations (
            id uuid PRIMARY KEY,
            user_id uuid NOT NULL,
            title text NOT NULL,
            engine_version text NOT NULL DEFAULT 'langchain-v1',
            last_sequence bigint NOT NULL DEFAULT 0,
            checkpoint_id text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX app_conversations_owner ON app_conversations(user_id, updated_at DESC);
        CREATE TABLE app_requests (
            user_id uuid NOT NULL,
            request_id uuid NOT NULL,
            conversation_id uuid NOT NULL REFERENCES app_conversations(id) ON DELETE CASCADE,
            payload_hash text NOT NULL,
            sequence bigint NOT NULL,
            status text NOT NULL CHECK (status IN ('running','complete','failed')),
            response jsonb,
            error_reason text,
            started_at timestamptz NOT NULL DEFAULT now(),
            completed_at timestamptz,
            PRIMARY KEY(user_id, request_id)
        );
        CREATE TABLE app_messages (
            id uuid PRIMARY KEY,
            conversation_id uuid NOT NULL REFERENCES app_conversations(id) ON DELETE CASCADE,
            request_id uuid NOT NULL,
            sequence bigint NOT NULL,
            role text NOT NULL CHECK(role IN ('user','assistant')),
            content text NOT NULL,
            sources jsonb NOT NULL DEFAULT '[]',
            citations jsonb NOT NULL DEFAULT '[]',
            document_choices jsonb NOT NULL DEFAULT '[]',
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE(conversation_id, request_id, role)
        );
        CREATE INDEX app_messages_order ON app_messages(conversation_id, sequence);
    """)


def downgrade():
    op.execute("DROP TABLE app_messages, app_requests, app_conversations")
