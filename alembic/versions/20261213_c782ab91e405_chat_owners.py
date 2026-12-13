"""Keep independent, nullable owners for chats and runs. Do not claim legacy rows."""
from alembic import op
import sqlalchemy as sa

revision = "c782ab91e405"
down_revision = "b391ce7a4d62"
branch_labels = None
depends_on = None

TABLES = ("sessions", "runs")


def _begin_sqlite_ddl() -> None:
    # sqlite3 may leave DDL outside Alembic's transaction until the revision UPDATE.
    conn = op.get_bind()
    if conn.dialect.name == "sqlite" and not conn.connection.driver_connection.in_transaction:
        conn.exec_driver_sql("BEGIN IMMEDIATE")


def upgrade() -> None:
    if not op.get_context().as_sql:
        _begin_sqlite_ddl()
    for table in TABLES:
        if op.get_context().dialect.name == "sqlite":
            # Rebuilding either parent can cascade into messages or detach runs.
            op.execute(f"ALTER TABLE {table} ADD COLUMN owner_id VARCHAR(36) REFERENCES users(id)")
        else:
            op.add_column(table, sa.Column(
                "owner_id", sa.String(36), sa.ForeignKey("users.id"), nullable=True
            ))
        op.create_index(f"ix_{table}_owner_id", table, ["owner_id"])


def downgrade() -> None:
    if op.get_context().as_sql:
        raise RuntimeError("Cannot verify chat and run ownership in offline mode")
    _begin_sqlite_ddl()
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        conn.exec_driver_sql("LOCK TABLE sessions, runs IN ACCESS EXCLUSIVE MODE")
    if conn.execute(sa.text(
        "SELECT 1 FROM sessions WHERE owner_id IS NOT NULL UNION ALL "
        "SELECT 1 FROM runs WHERE owner_id IS NOT NULL LIMIT 1"
    )).first() is not None:
        raise RuntimeError("Cannot downgrade with chat or run ownership data")
    for table in reversed(TABLES):
        op.drop_index(f"ix_{table}_owner_id", table_name=table)
        op.drop_column(table, "owner_id")
