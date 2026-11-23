"""Append-only predictions and first-reference evaluations."""
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from alembic import op

revision = "0002_forecast_monitoring"
down_revision = "0001_weather_history"
branch_labels = None
depends_on = None

def upgrade():
    op.create_table("model_predictions",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("location", sa.String(), nullable=False),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("target_date", sa.Date(), nullable=False),
        sa.Column("feature_cutoff_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_reference_date", sa.Date(), nullable=False),
        sa.Column("predicted_c", sa.Float(), nullable=False),
        sa.Column("model_sha256", sa.String(64), nullable=False),
        sa.Column("mlflow_run_id", sa.String()),
        sa.Column("features", JSONB, nullable=False),
        sa.Column("features_sha256", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("location", "issued_at", "model_sha256", name="uq_prediction_issue_model"))
    op.create_index("ix_model_predictions_target_date", "model_predictions", ["target_date"])
    op.create_table("model_evaluations",
        sa.Column("prediction_id", sa.Uuid, sa.ForeignKey("model_predictions.id"), primary_key=True),
        sa.Column("reference_source", sa.String(), nullable=False),
        sa.Column("reference_revision", sa.Integer(), nullable=False),
        sa.Column("actual_c", sa.Float(), nullable=False),
        sa.Column("error_c", sa.Float(), nullable=False),
        sa.Column("absolute_error_c", sa.Float(), nullable=False),
        sa.Column("squared_error_c", sa.Float(), nullable=False),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False))
def downgrade():
    op.drop_table("model_evaluations")
    op.drop_index("ix_model_predictions_target_date", table_name="model_predictions")
    op.drop_table("model_predictions")
