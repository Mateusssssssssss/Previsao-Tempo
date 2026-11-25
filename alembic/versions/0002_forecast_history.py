"""Persiste a versão, as entradas e a previsão emitida na mesma transação."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0002_forecast_history"
down_revision = "0001_weather_history"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Cria o histórico de previsões, suas entradas e as versões de modelo.

    Instala gatilhos para proteger a proveniência e a imutabilidade das emissões.
    """
    op.create_table(
        "model_versions",
        sa.Column("version", sa.String(64), primary_key=True),
        sa.Column("name", sa.Text, nullable=False),
        sa.Column("dataset_hash", sa.String(64), nullable=False),
    )
    op.create_table(
        "feature_snapshots",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("feature_cutoff_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_reference_date", sa.Date, nullable=False),
        sa.Column("features", JSONB, nullable=False),
        sa.Column("snapshot_hash", sa.String(64), nullable=False),
    )
    op.create_table(
        "model_predictions",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("location", sa.Text, nullable=False),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False, index=True),
        sa.Column("target_date", sa.Date, nullable=False, index=True),
        sa.Column("horizon_days", sa.Integer, nullable=False),
        sa.Column("temperature_max_c", sa.Float, nullable=False),
        sa.Column(
            "model_version", sa.String(64), sa.ForeignKey("model_versions.version"), nullable=False
        ),
        sa.Column(
            "feature_snapshot_id", sa.Uuid, sa.ForeignKey("feature_snapshots.id"), nullable=False
        ),
        sa.UniqueConstraint(
            "location", "target_date", "model_version", name="uq_prediction_issuance"
        ),
        sa.CheckConstraint("horizon_days = 1", name="ck_prediction_next_day"),
    )
    op.execute("""
        CREATE FUNCTION protect_forecast_history() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'O histórico de previsões é imutável.';
        END;
        $$
    """)
    op.execute("""
        CREATE TRIGGER protect_prediction BEFORE UPDATE OR DELETE ON model_predictions
        FOR EACH ROW EXECUTE FUNCTION protect_forecast_history()
    """)
    # As FKs já impedem excluir entradas ou versões associadas a uma previsão.
    op.execute("""
        CREATE TRIGGER protect_snapshot BEFORE UPDATE ON feature_snapshots
        FOR EACH ROW EXECUTE FUNCTION protect_forecast_history()
    """)
    op.execute("""
        CREATE TRIGGER protect_version BEFORE UPDATE ON model_versions
        FOR EACH ROW EXECUTE FUNCTION protect_forecast_history()
    """)


def downgrade() -> None:
    """Remove as tabelas na ordem das dependências e descarta a função dos gatilhos."""
    op.drop_table("model_predictions")
    op.drop_table("feature_snapshots")
    op.drop_table("model_versions")
    op.execute("DROP FUNCTION protect_forecast_history()")
