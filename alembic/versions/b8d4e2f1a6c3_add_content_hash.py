"""add content_hash to documents

sha256 of the stored text, so uploading identical content again does not re-embed it.

Revision ID: b8d4e2f1a6c3
Revises: a7c3d9e1b2f4
Create Date: 2026-12-14 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'b8d4e2f1a6c3'
down_revision: Union[str, Sequence[str], None] = 'a7c3d9e1b2f4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('documents', sa.Column('content_hash', sa.String(), nullable=True))
    op.execute("UPDATE documents SET content_hash = encode(sha256(convert_to(content, 'UTF8')), 'hex')")


def downgrade() -> None:
    op.drop_column('documents', 'content_hash')
