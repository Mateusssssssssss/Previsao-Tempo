"""Reúne as migrações de registro e de proveniência das previsões."""

revision = "0004_merge_model_history"
down_revision = ("0003_mlflow_provenance", "0003_model_registrations")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
