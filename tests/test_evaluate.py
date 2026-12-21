"""Unit tests for the evaluation metrics. They use fake passages and fake query functions: no LLM, no database."""

import json

from app.evaluate import (
    context_relevance,
    evaluate_case,
    failing_metrics,
    groundedness,
    render_markdown,
    run,
    summarize,
)
from app.schemas import ChunkMetadata, RetrievedPassage


def passage(source: str, section: str, content: str = "text") -> RetrievedPassage:
    return RetrievedPassage(content=content, metadata=ChunkMetadata(source=source, section=section))


CASE = {
    "id": "q1",
    "question": "How do controllers route requests?",
    "expected_refusal": False,
    "expected_source": "nestjs_controllers.md",
    "expected_section": "Routing",
    "answer_keywords": ["routing"],
}
REFUSAL_CASE = {"id": "q2", "question": "Who won the 1998 World Cup?", "expected_refusal": True}


class TestContextRelevance:
    def test_hit_on_first_passage(self):
        got = context_relevance([passage("nestjs_controllers.md", "Routing")], CASE)
        assert got == {"hit": True, "reciprocal_rank": 1.0, "source_precision": 1.0}

    def test_hit_on_second_passage_halves_the_rank_score(self):
        passages = [passage("other.md", "Intro"), passage("nestjs_controllers.md", "Routing")]
        got = context_relevance(passages, CASE)
        assert got["hit"] is True
        assert got["reciprocal_rank"] == 0.5
        assert got["source_precision"] == 0.5

    def test_right_file_wrong_section_is_a_miss(self):
        got = context_relevance([passage("nestjs_controllers.md", "Other section")], CASE)
        assert got["hit"] is False and got["reciprocal_rank"] == 0.0
        assert got["source_precision"] == 1.0

    def test_no_passages(self):
        assert context_relevance([], CASE) == {"hit": False, "reciprocal_rank": 0.0, "source_precision": 0.0}


class TestGroundedness:
    def test_answer_built_from_the_context_is_grounded(self):
        passages = [passage("a.md", "S", "Controllers handle incoming requests and return responses.")]
        got = groundedness("Controllers handle incoming requests.", passages, "What do controllers do?")
        assert got["grounded"] is True

    def test_invented_answer_is_not_grounded(self):
        passages = [passage("a.md", "S", "Controllers handle incoming requests.")]
        got = groundedness("Quantum entanglement powers submarine kitchens.", passages, "What do controllers do?")
        assert got["grounded"] is False

    def test_citation_tags_are_ignored(self):
        passages = [passage("a.md", "S", "Controllers handle incoming requests.")]
        with_tag = groundedness("Controllers handle requests. [Source: zzz.md, Section: Qqq]", passages, "q")
        assert with_tag["grounded"] is True

    def test_empty_answer(self):
        assert groundedness("", [], "q") == {"support": 0.0, "grounded": False}


class TestEvaluateCase:
    def test_answerable_case_gets_all_metrics(self):
        def fake(question, top_k):
            return {
                "answer": "Routing maps requests to handlers.",
                "is_refusal": False,
                "retrieved_passages": [passage("nestjs_controllers.md", "Routing", "Routing maps requests to handlers.")],
            }

        got = evaluate_case(CASE, fake, 3)
        assert got["context"]["hit"] is True
        assert got["refusal_correct"] is True
        assert got["keywords_present"] is True
        assert got["groundedness"]["grounded"] is True

    def test_missing_keyword_is_reported(self):
        def fake(question, top_k):
            return {"answer": "It depends.", "is_refusal": False, "retrieved_passages": []}

        assert evaluate_case(CASE, fake, 3)["keywords_present"] is False

    def test_empty_keyword_list_is_not_scored(self):
        case = {**CASE, "answer_keywords": []}

        def fake(question, top_k):
            return {"answer": "Anything.", "is_refusal": False, "retrieved_passages": []}

        assert "keywords_present" not in evaluate_case(case, fake, 3)

    def test_correct_refusal(self):
        def fake(question, top_k):
            return {"answer": "I am sorry, ...", "is_refusal": True, "retrieved_passages": []}

        got = evaluate_case(REFUSAL_CASE, fake, 3)
        assert got["refusal_correct"] is True
        assert "context" not in got and "groundedness" not in got

    def test_answering_a_question_that_should_be_refused_is_wrong(self):
        def fake(question, top_k):
            return {"answer": "France.", "is_refusal": False, "retrieved_passages": []}

        assert evaluate_case(REFUSAL_CASE, fake, 3)["refusal_correct"] is False

    def test_retrieval_only_skips_answer_metrics(self):
        def fake(question, top_k):
            return {"answer": None, "is_refusal": None, "retrieved_passages": [passage("nestjs_controllers.md", "Routing")]}

        got = evaluate_case(CASE, fake, 3)
        assert got["context"]["hit"] is True
        assert "refusal_correct" not in got and "groundedness" not in got

    def test_query_error_is_recorded_not_raised(self):
        def broken(question, top_k):
            raise RuntimeError("LLM call failed")

        assert evaluate_case(CASE, broken, 3) == {"id": "q1", "question": CASE["question"], "error": "LLM call failed"}


class TestSummaryAndThresholds:
    def test_summary_averages_and_leaves_unmeasured_metrics_empty(self):
        results = [
            {"context": {"hit": True, "reciprocal_rank": 1.0, "source_precision": 1.0}},
            {"context": {"hit": False, "reciprocal_rank": 0.0, "source_precision": 0.5}},
            {"error": "boom"},
        ]
        got = summarize(results)
        assert got["cases"] == 3 and got["errors"] == 1
        assert got["hit_rate"] == 0.5 and got["mrr"] == 0.5 and got["source_precision"] == 0.75
        assert got["groundedness"] is None and got["refusal_accuracy"] is None

    def test_only_measured_metrics_below_their_floor_fail(self):
        summary = {"hit_rate": 0.5, "groundedness": None, "refusal_accuracy": 0.9}
        assert failing_metrics(summary) == ["hit_rate"]

    def test_everything_meeting_the_floor_passes(self):
        assert failing_metrics({"hit_rate": 0.8, "groundedness": 1.0, "refusal_accuracy": 0.8}) == []


class TestRunAndReport:
    def test_run_adds_when_and_which_model(self, tmp_path):
        dataset = tmp_path / "d.json"
        dataset.write_text(json.dumps([REFUSAL_CASE]), encoding="utf-8")

        def fake(question, top_k):
            return {"answer": "No.", "is_refusal": True, "retrieved_passages": []}

        report = run(dataset, fake, 3)
        assert report["generated_at"] and report["model"] and report["retrieval_only"] is False
        assert report["summary"]["refusal_accuracy"] == 1.0

        offline = run(dataset, fake, 3, retrieval_only=True)
        assert offline["model"] is None and offline["retrieval_only"] is True

    def test_markdown_lists_scores_and_marks_unmeasured(self):
        report = {
            "generated_at": "2026-12-22T10:00:00+00:00",
            "model": "some/model",
            "retrieval_only": True,
            "top_k": 3,
            "summary": {"cases": 12, "errors": 0, "hit_rate": 1.0, "mrr": 0.938, "source_precision": 0.792,
                        "groundedness": None, "answer_keyword_rate": None, "refusal_accuracy": None},
        }
        text = render_markdown(report)
        assert "retrieval only (no LLM)" in text
        assert "| hit_rate | 1.0 | 0.8 |" in text
        assert "| groundedness | not measured | 0.8 |" in text
        assert "| mrr | 0.938 |  |" in text
