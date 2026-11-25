"""Vincula novas versões do modelo ao registro MLflow e preserva as emissões legadas."""

import sqlalchemy as sa

from alembic import op

revision = "0003_mlflow_provenance"
down_revision = "0002_forecast_history"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("model_versions", sa.Column("model_uri", sa.Text()))
    op.add_column("model_versions", sa.Column("mlflow_run_id", sa.Text()))
    op.add_column("model_versions", sa.Column("tracking_uri", sa.Text()))
    op.add_column("model_versions", sa.Column("model_sha256", sa.String(64)))


def downgrade() -> None:
    for column in ("model_sha256", "tracking_uri", "mlflow_run_id", "model_uri"):
        op.drop_column("model_versions", column)
