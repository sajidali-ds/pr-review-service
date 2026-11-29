"""job state for the background queue: retry time, queue job id, attempts counter

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("reviews", sa.Column("next_retry_at", sa.DateTime(timezone=True)))
    op.add_column("reviews", sa.Column("rq_job_id", sa.Text))
    # attempts now counts how many times a worker STARTED the review (0 until the first run)
    op.alter_column("reviews", "attempts", server_default="0")
    op.execute("UPDATE reviews SET attempts = 0 WHERE status = 'queued'")
    op.create_index("ix_reviews_status", "reviews", ["status"])


def downgrade() -> None:
    op.drop_index("ix_reviews_status", table_name="reviews")
    op.alter_column("reviews", "attempts", server_default="1")
    op.drop_column("reviews", "rq_job_id")
    op.drop_column("reviews", "next_retry_at")
