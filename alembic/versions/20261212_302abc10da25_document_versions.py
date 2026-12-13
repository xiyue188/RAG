"""Document identity and immutable published versions; no legacy data claims."""
from alembic import op
import sqlalchemy as sa

revision = "302abc10da25"
down_revision = "85b38f6f3e90"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "documents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("kb_id", sa.String(36), nullable=False),
        sa.Column("filename", sa.String(512), nullable=False),
        sa.UniqueConstraint("kb_id", "filename", name="uq_library_filename"),
    )
    op.create_table(
        "document_versions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("document_id", sa.String(36), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("active", sa.Boolean(create_constraint=True, name="ck_version_active"), nullable=False),
        sa.Column("source_sha256", sa.String(64), nullable=False),
        sa.Column("collection_name", sa.String(512), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("task_id", sa.String(36), sa.ForeignKey("ingest_tasks.id"), unique=True),
        sa.CheckConstraint("chunk_count > 0", name="ck_version_has_chunks"),
    )
    op.create_index("uq_document_active_version", "document_versions", ["document_id"],
                    unique=True, sqlite_where=sa.text("active = 1"),
                    postgresql_where=sa.text("active"))


def downgrade():
    if op.get_bind().execute(sa.text(
        "SELECT 1 FROM documents UNION ALL SELECT 1 FROM document_versions LIMIT 1"
    )).first():
        raise RuntimeError("Cannot downgrade non-empty document catalog; restore a snapshot")
    op.drop_table("document_versions")
    op.drop_table("documents")
