"""add project_id to documents and document_chunks

Documents and their chunks now belong to a project (the API's `projects` table, same database).
Existing rows keep `project_id` NULL: they are the unscoped sample documents and no project can see them.
A filename is unique inside one project; the unscoped documents keep one shared namespace.

Revision ID: a7c3d9e1b2f4
Revises: 66455548fd79
Create Date: 2026-12-10 18:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a7c3d9e1b2f4'
down_revision: Union[str, Sequence[str], None] = '66455548fd79'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('documents', sa.Column('project_id', sa.Uuid(), nullable=True))
    op.add_column('document_chunks', sa.Column('project_id', sa.Uuid(), nullable=True))

    # Filenames were globally unique; they are now unique per project.
    op.drop_constraint('documents_filename_key', 'documents', type_='unique')
    op.create_index(
        'uq_documents_project_filename', 'documents', ['project_id', 'filename'],
        unique=True, postgresql_where=sa.text('project_id IS NOT NULL'),
    )
    op.create_index(
        'uq_documents_unscoped_filename', 'documents', ['filename'],
        unique=True, postgresql_where=sa.text('project_id IS NULL'),
    )
    op.create_index(op.f('ix_document_chunks_project_id'), 'document_chunks', ['project_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_document_chunks_project_id'), table_name='document_chunks')
    op.drop_index('uq_documents_unscoped_filename', table_name='documents')
    op.drop_index('uq_documents_project_filename', table_name='documents')
    # Restoring a global unique filename fails if two projects now hold the same name; remove those first.
    op.create_unique_constraint('documents_filename_key', 'documents', ['filename'])
    op.drop_column('document_chunks', 'project_id')
    op.drop_column('documents', 'project_id')
