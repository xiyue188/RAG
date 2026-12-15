"""Record account upload requests without claiming existing local tasks."""

from alembic import op
import sqlalchemy as sa


revision = "f30913dfad3e"
down_revision = "af90d54315b0"
branch_labels = None
depends_on = None

_COLUMNS = {
    "kb_id": 36,
    "actor_id": 36,
    "member_id": 36,
    "operation_id": 128,
    "document_id": 36,
    "expected_version": 36,
    "retry_of": 36,
    "source_sha256": 64,
}


def _begin_sqlite_write() -> None:
    # sqlite3 starts a transaction on DML, too late for the batch CREATE TABLE.
    # Include that DDL in Alembic's transaction even on an empty database.
    if op.get_bind().dialect.name == "sqlite":
        op.execute("UPDATE ingest_tasks SET id = id WHERE 0")


def upgrade() -> None:
    _begin_sqlite_write()
    with op.batch_alter_table("ingest_tasks") as batch:
        for name, length in _COLUMNS.items():
            batch.add_column(sa.Column(name, sa.String(length), nullable=True))
        batch.create_foreign_key("fk_ingest_tasks_kb", "libraries", ["kb_id"], ["id"])
        batch.create_foreign_key("fk_ingest_tasks_actor", "users", ["actor_id"], ["id"])
        batch.create_unique_constraint("uq_ingest_tasks_operation", ["kb_id", "actor_id", "operation_id"])


def downgrade() -> None:
    _begin_sqlite_write()
    if op.get_bind().dialect.name == "postgresql":
        # Keep new writes out between checking the metadata and dropping it.
        op.execute("LOCK TABLE ingest_tasks IN ACCESS EXCLUSIVE MODE")
    tasks = sa.table("ingest_tasks", *(sa.column(name) for name in _COLUMNS))
    populated = sa.or_(*(column.is_not(None) for column in tasks.c))
    if op.get_bind().scalar(sa.select(sa.exists().where(populated))):
        raise RuntimeError("Cannot drop non-empty ingest task metadata")

    with op.batch_alter_table("ingest_tasks") as batch:
        batch.drop_constraint("uq_ingest_tasks_operation", type_="unique")
        batch.drop_constraint("fk_ingest_tasks_actor", type_="foreignkey")
        batch.drop_constraint("fk_ingest_tasks_kb", type_="foreignkey")
        for name in _COLUMNS:
            batch.drop_column(name)
