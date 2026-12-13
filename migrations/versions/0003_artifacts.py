"""Generated answer documents belong to one accepted user request."""

from alembic import op

revision = "0003_artifacts"
down_revision = "0002_sources"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""CREATE TABLE app_artifacts (
        id uuid PRIMARY KEY, user_id uuid NOT NULL, request_id uuid NOT NULL,
        filename text NOT NULL, media_type text NOT NULL, sha256 text NOT NULL,
        object_key text NOT NULL, object_version text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        FOREIGN KEY(user_id,request_id) REFERENCES app_requests(user_id,request_id)
            ON DELETE CASCADE
    )""")


def downgrade():
    op.execute("DROP TABLE app_artifacts")
