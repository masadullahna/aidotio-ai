"""Test setup: point the app at a dummy database and a known internal key BEFORE it is imported.

Environment variables beat .env, so the real Neon URLs from .env can never be used by a test.
"""

import os

os.environ["DATABASE_URL"] = "postgresql://nobody:nothing@127.0.0.1:1/never_connected"
os.environ["DATABASE_URL_POOLED"] = ""
os.environ["INTERNAL_API_KEY"] = "test-internal-key"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.vector_service import vector_service  # noqa: E402

AUTH = {"x-internal-key": "test-internal-key"}


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth() -> dict:
    return dict(AUTH)


PROJECT_ID = "11111111-1111-4111-8111-111111111111"
OTHER_PROJECT_ID = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def store(monkeypatch):
    """Replaces every database-touching method of the vector service with an in-memory fake, one document map per project."""

    class FakeStore:
        def __init__(self):
            self.by_project: dict[str, dict[str, str]] = {}
            self.calls: list[tuple] = []

        @property
        def documents(self) -> dict[str, str]:
            """Documents of the default test project."""
            return self.by_project.setdefault(PROJECT_ID, {})

        @property
        def other_documents(self) -> dict[str, str]:
            """Documents of a second project, to check isolation."""
            return self.by_project.setdefault(OTHER_PROJECT_ID, {})

        def of(self, project_id) -> dict[str, str]:
            return self.by_project.setdefault(str(project_id), {})

    fake = FakeStore()

    def add_document(filename, content, project_id=None, force=False):
        fake.calls.append(("add_document", filename, str(project_id)))
        fake.of(project_id)[filename] = content
        return 3

    def get_document_content(filename, project_id=None):
        return fake.of(project_id).get(filename)

    def list_documents(project_id=None):
        from app.schemas import DocumentInfo

        return [DocumentInfo(filename=n, chunks=3) for n in sorted(fake.of(project_id))]

    def delete_document(filename, project_id=None):
        fake.calls.append(("delete_document", filename, str(project_id)))
        return 3 if fake.of(project_id).pop(filename, None) is not None else 0

    def index_documents():
        fake.calls.append(("index_documents",))
        return 10

    for name, fn in [
        ("add_document", add_document),
        ("get_document_content", get_document_content),
        ("list_documents", list_documents),
        ("delete_document", delete_document),
        ("index_documents", index_documents),
    ]:
        monkeypatch.setattr(vector_service, name, fn)
    return fake
