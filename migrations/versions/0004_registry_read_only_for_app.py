"""Only the owner role may register or activate models; live services only read the registry.

Revision ID: 0004
Revises: 0003
"""

import os
import re

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def _app_user() -> str:
    user = os.getenv("APP_DB_USER", "cableguard_app")
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", user):
        raise ValueError(f"APP_DB_USER must be a plain lower-case identifier, got {user!r}")
    return user


def upgrade() -> None:
    op.execute(f"REVOKE INSERT, UPDATE, DELETE ON model_registry FROM {_app_user()}")


def downgrade() -> None:
    op.execute(f"GRANT INSERT, UPDATE, DELETE ON model_registry TO {_app_user()}")
