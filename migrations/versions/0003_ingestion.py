"""Global event IDs, Parquet row locators and stable rejection IDs.

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("das_windows", sa.Column("parquet_row", sa.Integer(), nullable=True))
    op.add_column("ingest_rejections", sa.Column("rejection_id", sa.UUID(), nullable=True))
    op.create_unique_constraint(op.f("uq_ingest_rejections_rejection_id"), "ingest_rejections", ["rejection_id"])
    op.create_table(
        "ingested_events",
        sa.Column("event_id", sa.UUID(), nullable=False),
        sa.Column("topic", sa.String(64), nullable=False),
        sa.Column("run_id", sa.String(64), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("parquet_path", sa.Text(), nullable=True),
        sa.Column("parquet_row", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["run_id"], ["scenario_runs.run_id"], name=op.f("fk_ingested_events_run_id_scenario_runs")
        ),
        sa.PrimaryKeyConstraint("event_id", name=op.f("pk_ingested_events")),
    )
    # Historical rows have no batch row locator. Preserve any existing DAS path.
    op.execute(
        """
        DO $$
        BEGIN
            INSERT INTO ingested_events (event_id, topic, run_id, ts, parquet_path)
            SELECT event_id, 'das.window', run_id, ts, parquet_path FROM das_windows
            UNION ALL
            SELECT event_id, 'ais.position', run_id, ts, NULL FROM ais_positions;
        EXCEPTION WHEN unique_violation THEN
            RAISE EXCEPTION 'Duplicate historical event IDs in das_windows or ais_positions. '
                'Resolve the conflicting IDs before upgrading to 0003.';
        END $$;
        """
    )


def downgrade() -> None:
    op.drop_table("ingested_events")
    op.drop_constraint(op.f("uq_ingest_rejections_rejection_id"), "ingest_rejections", type_="unique")
    op.drop_column("ingest_rejections", "rejection_id")
    op.drop_column("das_windows", "parquet_row")
