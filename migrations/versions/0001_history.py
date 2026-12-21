"""Таблицы истории: фото и лица на них"""
import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "requests",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model", sa.String(50), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("faces_found", sa.Integer(), nullable=False),
        sa.Column("reason", sa.String(30), nullable=True),
        sa.Column("time_ms", sa.Integer(), nullable=False),
    )
    op.create_index("ix_requests_model", "requests", ["model"])
    op.create_table(
        "faces",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("request_id", sa.Integer(), sa.ForeignKey("requests.id", ondelete="CASCADE"), nullable=False),
        sa.Column("size_px", sa.Integer(), nullable=False),
        sa.Column("state", sa.String(30), nullable=False),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("reason", sa.String(30), nullable=True),
    )
    op.create_index("ix_faces_request_id", "faces", ["request_id"])
    op.create_index("ix_faces_state", "faces", ["state"])


def downgrade() -> None:
    op.drop_table("faces")
    op.drop_table("requests")
