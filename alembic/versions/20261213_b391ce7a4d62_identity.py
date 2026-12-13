"""Add accounts and login sessions without assigning legacy records."""
from alembic import op
import sqlalchemy as sa

revision = "b391ce7a4d62"
down_revision = "302abc10da25"
branch_labels = None
depends_on = None


def _begin_sqlite_ddl() -> None:
    # Legacy sqlite3 skips BEGIN for DDL. Keep both tables and Alembic's
    # revision write atomic, and exclude writers before checking for rows.
    conn = op.get_bind()
    if conn.dialect.name == "sqlite" and not conn.connection.driver_connection.in_transaction:
        conn.exec_driver_sql("BEGIN IMMEDIATE")


def upgrade() -> None:
    if not op.get_context().as_sql:
        _begin_sqlite_ddl()
    op.create_table(
        "users",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(16), nullable=False, server_default="user"),
        sa.Column("active", sa.Boolean(create_constraint=True, name="ck_users_active"),
                  nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("username", name="uq_users_username"),
        sa.CheckConstraint("role IN ('user', 'admin')", name="ck_users_role"),
        sa.CheckConstraint("length(id) = 36", name="ck_users_id_length"),
        sa.CheckConstraint("length(username) BETWEEN 1 AND 64", name="ck_users_username_length"),
        sa.CheckConstraint("length(password_hash) BETWEEN 1 AND 255", name="ck_users_hash_length"),
    )
    op.create_table(
        "login_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("length(token_hash) = 64", name="ck_login_sessions_hash_length"),
    )
    op.create_index("ix_login_sessions_user_id", "login_sessions", ["user_id"])
    op.create_index("ix_login_sessions_expires_at", "login_sessions", ["expires_at"])


def downgrade() -> None:
    if op.get_context().as_sql:
        raise RuntimeError("Cannot verify empty identity tables in offline mode")
    _begin_sqlite_ddl()
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        conn.exec_driver_sql("LOCK TABLE users, login_sessions IN ACCESS EXCLUSIVE MODE")
    if conn.execute(sa.text(
        "SELECT 1 FROM users UNION ALL SELECT 1 FROM login_sessions LIMIT 1"
    )).first() is not None:
        raise RuntimeError("Cannot downgrade non-empty identity tables; restore a snapshot")
    op.drop_table("login_sessions")
    op.drop_table("users")
