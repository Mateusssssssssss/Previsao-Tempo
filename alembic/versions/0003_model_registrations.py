"""Associa versões imutáveis da API aos registros verificados no MLflow."""

import sqlalchemy as sa

from alembic import op

revision = "0003_model_registrations"
down_revision = "0002_forecast_history"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_registrations",
        sa.Column("tracking_uri", sa.Text, primary_key=True),
        sa.Column("model_uri", sa.Text, primary_key=True),
        sa.Column(
            "model_version",
            sa.String(64),
            sa.ForeignKey("model_versions.version"),
            nullable=False,
            index=True,
        ),
        sa.Column("mlflow_run_id", sa.Text, nullable=False),
        sa.Column(
            "verified_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.execute("""
        CREATE TRIGGER protect_registration BEFORE UPDATE OR DELETE ON model_registrations
        FOR EACH ROW EXECUTE FUNCTION protect_forecast_history()
    """)


def downgrade() -> None:
    op.drop_table("model_registrations")
