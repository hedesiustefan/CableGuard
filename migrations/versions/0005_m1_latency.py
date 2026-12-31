"""Per-window M1 latency: wall-clock time from broker send to the stored output.

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("das_windows", sa.Column("broker_timestamp_ms", sa.BigInteger(), nullable=True))
    op.add_column("m1_outputs", sa.Column("latency_ms", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("m1_outputs", "latency_ms")
    op.drop_column("das_windows", "broker_timestamp_ms")
