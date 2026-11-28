"""Mantém o estado dos alertas de drift por local e versão de modelo."""

import sqlalchemy as sa

from alembic import op

revision = "0005_drift_notifications"
down_revision = "0004_merge_model_history"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "drift_notifications",
        sa.Column("location", sa.Text(), primary_key=True),
        sa.Column(
            "model_version",
            sa.String(64),
            sa.ForeignKey("model_versions.version"),
            primary_key=True,
        ),
        sa.Column("window_end", sa.Date(), nullable=False),
        sa.Column("alert_started_on", sa.Date()),
        sa.Column("dispatched_at", sa.DateTime(timezone=True)),
    )


def downgrade() -> None:
    op.drop_table("drift_notifications")
