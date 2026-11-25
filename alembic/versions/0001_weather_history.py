"""Cria histórico meteorológico diário e trilha de ingestão."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0001_weather_history"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Cria o histórico meteorológico e as tabelas de auditoria da coleta."""
    op.create_table(
        "ingestion_runs",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("request_key", sa.String(64), nullable=False, index=True),
        sa.Column("endpoint", sa.Text, nullable=False),
        sa.Column("parameters", JSONB, nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("status", sa.String(12), nullable=False),
        sa.Column("record_count", sa.Integer),
        sa.Column("payload_hash", sa.String(64)),
        sa.Column("error_type", sa.Text),
        sa.CheckConstraint("status IN ('running', 'completed', 'failed')", name="ck_run_status"),
    )
    op.create_table(
        "weather_observations",
        sa.Column("location", sa.Text, primary_key=True),
        sa.Column("source", sa.Text, primary_key=True),
        sa.Column("product", sa.Text, primary_key=True),
        sa.Column("valid_on", sa.Date, primary_key=True),
        sa.Column("latitude", sa.Float, nullable=False),
        sa.Column("longitude", sa.Float, nullable=False),
        sa.Column("timezone", sa.Text, nullable=False),
        sa.Column("temperature_2m_max", sa.Float, nullable=False),
        sa.Column("temperature_2m_min", sa.Float, nullable=False),
        sa.Column("precipitation_sum", sa.Float, nullable=False),
        sa.Column("ingestion_run_id", sa.Uuid, sa.ForeignKey("ingestion_runs.id"), nullable=False),
        sa.Column("last_checked_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revision", sa.Integer, nullable=False),
        sa.CheckConstraint(
            "temperature_2m_min <= temperature_2m_max", name="ck_temperature_order"
        ),
        sa.CheckConstraint("precipitation_sum >= 0", name="ck_precipitation_nonnegative"),
    )


def downgrade() -> None:
    """Remove o histórico meteorológico antes de remover a tabela das coletas."""
    op.drop_table("weather_observations")
    op.drop_table("ingestion_runs")
