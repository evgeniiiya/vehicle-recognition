import sqlalchemy as sa
from alembic import op

revision = "0002_model"
down_revision = "0001_predictions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "predictions",
        sa.Column("model", sa.String(64), nullable=False, server_default="HOG + LogisticRegression"),
    )


def downgrade() -> None:
    op.drop_column("predictions", "model")
