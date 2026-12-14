"""HTTP tests for the AI service: the shared-secret check and the document endpoints."""

import pytest

from app.config import settings
from tests.conftest import OTHER_PROJECT_ID, PROJECT_ID

PID = {"project_id": PROJECT_ID}

PROTECTED = [
    ("GET", "/documents"),
    ("POST", "/documents"),
    ("POST", "/documents/a.md/reindex"),
    ("DELETE", "/documents/a.md"),
    ("POST", "/index"),
    ("POST", "/query"),
    ("POST", "/query/stream"),
]


class TestInternalKey:
    def test_health_and_root_are_public(self, client):
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200

    @pytest.mark.parametrize("method,path", PROTECTED)
    def test_no_key_is_rejected(self, client, store, method, path):
        assert client.request(method, path).status_code == 401
        assert store.calls == []

    @pytest.mark.parametrize("method,path", PROTECTED)
    def test_wrong_key_is_rejected(self, client, store, method, path):
        res = client.request(method, path, headers={"x-internal-key": "wrong"})
        assert res.status_code == 401
        assert store.calls == []

    def test_a_key_that_is_only_a_prefix_of_the_real_one_is_rejected(self, client, store):
        res = client.get("/documents", params=PID, headers={"x-internal-key": "test-internal"})
        assert res.status_code == 401

    def test_the_right_key_is_accepted(self, client, store, auth):
        assert client.get("/documents", params=PID, headers=auth).status_code == 200


class TestUpload:
    def upload(self, client, auth, name, data, content_type="text/markdown"):
        return client.post(
            "/documents", headers=auth, data=PID, files={"file": (name, data, content_type)}
        )

    def test_markdown_is_stored_and_indexed(self, client, store, auth):
        res = self.upload(client, auth, "guide.md", b"# Guide\n\nHello")

        assert res.status_code == 200
        assert res.json()["filename"] == "guide.md"
        assert res.json()["indexed_chunks"] == 3
        assert store.documents["guide.md"] == "# Guide\n\nHello"

    def test_txt_is_accepted(self, client, store, auth):
        assert self.upload(client, auth, "notes.txt", b"plain", "text/plain").status_code == 200

    @pytest.mark.parametrize(
        ("name", "data", "stored"),
        [
            ("cfg.json", b'{"port":8080}', '"port": 8080'),
            ("cfg.yaml", b"port: 8080\n", "port: 8080"),
            ("cfg.yml", b"port: 8080\n", "port: 8080"),
            ("table.csv", b"name,role\nAda,Engineer\n", "role: Engineer"),
            ("page.html", b"<h1>Guide</h1><script>x()</script>", "# Guide"),
        ],
    )
    def test_each_new_text_format_is_converted_before_storing(
        self, client, store, auth, name, data, stored
    ):
        res = self.upload(client, auth, name, data, "application/octet-stream")

        assert res.status_code == 200
        assert stored in store.documents[name]
        assert "x()" not in store.documents[name]

    @pytest.mark.parametrize(
        ("name", "data"),
        [
            ("bad.json", b'{"a": '),
            ("header_only.csv", b"a,b,c\n"),
            ("blank.yaml", b"\n"),
            ("script_only.html", b"<script>x()</script>"),
            ("fake.pdf", b"not a pdf"),
        ],
    )
    def test_unreadable_files_are_rejected_with_a_reason(self, client, store, auth, name, data):
        res = self.upload(client, auth, name, data, "application/octet-stream")

        assert res.status_code == 400
        assert res.json()["detail"]
        assert store.documents == {}

    def test_a_path_in_the_filename_is_stripped(self, client, store, auth):
        res = self.upload(client, auth, "../../etc/evil.md", b"# x")

        assert res.status_code == 200
        assert res.json()["filename"] == "evil.md"
        assert list(store.documents) == ["evil.md"]

    @pytest.mark.parametrize("name", ["tool.exe", "image.png", "noextension", "legacy.doc"])
    def test_other_file_types_are_rejected(self, client, store, auth, name):
        res = self.upload(client, auth, name, b"data", "application/octet-stream")
        assert res.status_code == 400
        assert store.documents == {}

    def test_a_file_that_is_not_utf8_is_rejected(self, client, store, auth):
        res = self.upload(client, auth, "bad.md", b"\xff\xfe\x00bad")
        assert res.status_code == 400
        assert store.documents == {}

    @pytest.mark.parametrize("data", [b"", b"   \n\n  "])
    def test_an_empty_file_is_rejected(self, client, store, auth, data):
        assert self.upload(client, auth, "empty.md", data).status_code == 400
        assert store.documents == {}

    def test_a_file_over_the_size_limit_is_rejected(self, client, store, auth):
        res = self.upload(client, auth, "big.md", b"a" * (settings.max_upload_bytes + 1))
        assert res.status_code == 413
        assert store.documents == {}

    def test_a_file_exactly_at_the_limit_is_accepted(self, client, store, auth):
        assert self.upload(client, auth, "edge.md", b"a" * settings.max_upload_bytes).status_code == 200

    def test_a_request_without_a_file_is_rejected(self, client, store, auth):
        assert client.post("/documents", headers=auth, data=PID).status_code == 422


class TestDocumentManagement:
    def test_list_returns_filenames_with_chunk_counts(self, client, store, auth):
        store.documents.update({"b.md": "x", "a.md": "y"})
        res = client.get("/documents", params=PID, headers=auth)

        assert res.status_code == 200
        assert res.json() == {
            "documents": [{"filename": "a.md", "chunks": 3}, {"filename": "b.md", "chunks": 3}]
        }

    def test_reindex_a_stored_document(self, client, store, auth):
        store.documents["a.md"] = "# A\n\ntext"
        res = client.post("/documents/a.md/reindex", params=PID, headers=auth)

        assert res.status_code == 200
        assert ("add_document", "a.md", PROJECT_ID) in store.calls

    def test_reindex_of_an_unknown_document_is_404(self, client, store, auth):
        assert client.post("/documents/missing.md/reindex", params=PID, headers=auth).status_code == 404

    def test_reindex_of_a_blank_stored_document_is_400(self, client, store, auth):
        store.documents["blank.md"] = "  \n"
        assert client.post("/documents/blank.md/reindex", params=PID, headers=auth).status_code == 400

    def test_delete_removes_the_document(self, client, store, auth):
        store.documents["a.md"] = "x"
        res = client.delete("/documents/a.md", params=PID, headers=auth)

        assert res.status_code == 200
        assert res.json()["deleted_chunks"] == 3
        assert "a.md" not in store.documents

    def test_delete_of_an_unknown_document_is_404(self, client, store, auth):
        assert client.delete("/documents/missing.md", params=PID, headers=auth).status_code == 404

    def test_delete_cannot_be_pointed_at_another_path(self, client, store, auth):
        store.documents["passwd"] = "x"
        res = client.delete("/documents/..%2F..%2Fpasswd", params=PID, headers=auth)

        assert res.status_code == 404
        assert store.documents == {"passwd": "x"}

    def test_index_seeds_from_the_docs_directory(self, client, store, auth):
        res = client.post("/index", headers=auth)
        assert res.status_code == 200
        assert res.json()["indexed_chunks"] == 10


class TestQueryValidation:
    @pytest.mark.parametrize("path", ["/query", "/query/stream"])
    @pytest.mark.parametrize("question", ["", "   "])
    def test_a_blank_question_is_rejected(self, client, auth, path, question):
        assert client.post(path, headers=auth, json={"question": question, **PID}).status_code == 400

    @pytest.mark.parametrize("path", ["/query", "/query/stream"])
    def test_a_missing_question_is_rejected(self, client, auth, path):
        assert client.post(path, headers=auth, json=dict(PID)).status_code == 422

    def test_top_k_must_be_at_least_one(self, client, auth):
        res = client.post("/query", headers=auth, json={"question": "hi", "top_k": 0, **PID})
        assert res.status_code == 422


class TestProjectScoping:
    """Documents and retrieval always belong to one project."""

    def test_a_project_id_is_required_everywhere(self, client, store, auth):
        assert client.get("/documents", headers=auth).status_code == 422
        assert client.delete("/documents/a.md", headers=auth).status_code == 422
        assert client.post("/documents/a.md/reindex", headers=auth).status_code == 422
        assert client.post(
            "/documents", headers=auth, files={"file": ("a.md", b"# x", "text/markdown")}
        ).status_code == 422
        assert client.post("/query", headers=auth, json={"question": "hi"}).status_code == 422

    def test_a_project_id_must_be_a_uuid(self, client, store, auth):
        assert client.get("/documents", params={"project_id": "nope"}, headers=auth).status_code == 422

    def test_upload_stores_the_document_in_the_given_project_only(self, client, store, auth):
        res = client.post(
            "/documents",
            headers=auth,
            data={"project_id": OTHER_PROJECT_ID},
            files={"file": ("a.md", b"# A", "text/markdown")},
        )

        assert res.status_code == 200
        assert store.other_documents == {"a.md": "# A"}
        assert store.documents == {}

    def test_list_shows_only_the_requested_projects_documents(self, client, store, auth):
        store.documents["mine.md"] = "x"
        store.other_documents["theirs.md"] = "y"

        res = client.get("/documents", params=PID, headers=auth)

        assert [d["filename"] for d in res.json()["documents"]] == ["mine.md"]

    def test_the_same_filename_can_live_in_two_projects(self, client, store, auth):
        store.documents["a.md"] = "mine"
        store.other_documents["a.md"] = "theirs"

        assert client.delete("/documents/a.md", params=PID, headers=auth).status_code == 200

        assert "a.md" not in store.documents
        assert store.other_documents == {"a.md": "theirs"}

    def test_a_document_of_another_project_cannot_be_deleted_or_reindexed(self, client, store, auth):
        store.other_documents["secret.md"] = "x"

        assert client.delete("/documents/secret.md", params=PID, headers=auth).status_code == 404
        assert client.post("/documents/secret.md/reindex", params=PID, headers=auth).status_code == 404
        assert store.other_documents == {"secret.md": "x"}

    def test_a_query_is_answered_from_the_requested_project(self, client, auth, monkeypatch):
        from app.rag_service import rag_service

        seen = {}

        def fake_query(question, top_k=3, project_id=None):
            seen["project_id"] = str(project_id)
            return {"answer": "ok", "citations": [], "is_refusal": False, "retrieved_passages": []}

        monkeypatch.setattr(rag_service, "query", fake_query)

        res = client.post("/query", headers=auth, json={"question": "hi", **PID})

        assert res.status_code == 200
        assert seen["project_id"] == PROJECT_ID
