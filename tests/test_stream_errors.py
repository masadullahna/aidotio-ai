"""The streaming endpoint must tell the client when the LLM fails, not just stop."""

import asyncio
import json

from app.rag_service import RAGService
from app.schemas import RetrievedPassage, ChunkMetadata


class FailingChain:
    def __init__(self, tokens_before_failure):
        self.tokens = tokens_before_failure

    async def astream(self, _inputs):
        for token in self.tokens:
            yield token
        raise TimeoutError("model timed out")


def collect(service: RAGService) -> list:
    async def run():
        return [event async for event in service.stream_query("What is a provider?", 3)]

    return asyncio.run(run())


def make_service(monkeypatch, tokens):
    service = RAGService()
    passage = RetrievedPassage(content="text", metadata=ChunkMetadata(source="a.md", section="S"))
    monkeypatch.setattr(service, "_prepare_context", lambda *a, **k: ([passage], ["Source: a.md, Section: S"], "text"))
    monkeypatch.setattr(service, "get_stream_chain", lambda: FailingChain(tokens))
    return service


def payloads(events):
    return [json.loads(e[len("data: "):]) for e in events if e.strip() != "data: [DONE]"]


def test_llm_failure_before_any_token_sends_an_error_event(monkeypatch):
    events = collect(make_service(monkeypatch, []))
    kinds = [p["type"] for p in payloads(events)]
    assert kinds == ["meta", "error"]
    assert events[-1] == "data: [DONE]\n\n"


def test_llm_failure_after_some_tokens_keeps_them_and_adds_an_error_event(monkeypatch):
    events = collect(make_service(monkeypatch, ["Hel", "lo"]))
    got = payloads(events)
    assert [p["type"] for p in got] == ["meta", "token", "token", "error"]
    assert "try again" in got[-1]["message"].lower()
