"""Add owned libraries and revocable memberships without claiming existing documents."""
from alembic import op
import sqlalchemy as sa

revision = "af90d54315b0"
down_revision = "c782ab91e405"
branch_labels = None
depends_on = None

# Freeze the whitespace set used by str.strip() at this revision.
_NAME_WHITESPACE = (
    " \t\n\v\f\r\x1c\x1d\x1e\x1f\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004"
    "\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)


def _begin_sqlite_ddl() -> None:
    # Legacy sqlite3 otherwise commits DDL before Alembic updates the revision.
    conn = op.get_bind()
    if conn.dialect.name == "sqlite" and not conn.connection.driver_connection.in_transaction:
        conn.exec_driver_sql("BEGIN IMMEDIATE")


def upgrade() -> None:
    if not op.get_context().as_sql:
        _begin_sqlite_ddl()
    op.create_table(
        "libraries",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("owner_id", sa.String(36), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("length(id) = 36", name="ck_libraries_id_length"),
        sa.CheckConstraint(
            f"name = trim(name, '{_NAME_WHITESPACE}') AND length(name) BETWEEN 1 AND 80",
            name="ck_libraries_name",
        ),
    )
    op.create_index("ix_libraries_owner_id", "libraries", ["owner_id"])
    op.create_table(
        "library_members",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("kb_id", sa.String(36), sa.ForeignKey("libraries.id"), nullable=False),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("kb_id", "user_id", name="uq_library_members_kb_user"),
        sa.CheckConstraint("length(id) = 36", name="ck_library_members_id_length"),
        sa.CheckConstraint("role IN ('editor', 'viewer')", name="ck_library_members_role"),
    )
    op.create_index("ix_library_members_user_id", "library_members", ["user_id"])


def downgrade() -> None:
    if op.get_context().as_sql:
        raise RuntimeError("Cannot verify empty library tables in offline mode")
    _begin_sqlite_ddl()
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        conn.exec_driver_sql("LOCK TABLE libraries, library_members IN ACCESS EXCLUSIVE MODE")
    if conn.execute(sa.text(
        "SELECT 1 FROM libraries UNION ALL SELECT 1 FROM library_members LIMIT 1"
    )).first() is not None:
        raise RuntimeError("Cannot downgrade non-empty library tables; restore a snapshot")
    op.drop_table("library_members")
    op.drop_table("libraries")
