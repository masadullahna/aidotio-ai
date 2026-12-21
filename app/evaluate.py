"""Automated RAG evaluation: context relevance, groundedness and refusal correctness.

Usage (from the aidotio-ai folder):
    uv run python -m app.evaluate                    # full run (calls the LLM)
    uv run python -m app.evaluate --retrieval-only   # retrieval metrics only, no LLM
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.config import settings
from app.schemas import RetrievedPassage
from app.vector_service import vector_service

DEFAULT_DATASET = Path("evals/dataset.json")
DEFAULT_REPORT = Path("evals/last_report.json")
DEFAULT_MARKDOWN = Path("evals/report.md")

THRESHOLDS = {"hit_rate": 0.8, "groundedness": 0.8, "refusal_accuracy": 0.8}
GROUNDED_TOKEN_SUPPORT = 0.6

STOPWORDS = frozenset(
    "the and for are but not you all any can had her was one our out has have its that this "
    "with from they will would there their what which when where how why who whom been being "
    "into than then them these those your about also such only other some more most very".split()
)
CITATION_PATTERN = re.compile(r"\[?Source:[^\]\n]*\]?", re.IGNORECASE)

QueryFn = Callable[[str, int], Dict[str, Any]]


def _tokens(text: str) -> List[str]:
    """Lowercase alphanumeric tokens of length >= 3 with stopwords removed."""
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) >= 3 and t not in STOPWORDS]


def context_relevance(passages: List[RetrievedPassage], case: Dict[str, Any]) -> Dict[str, Any]:
    """Score whether retrieval surfaced the expected source and section, and how early."""
    source, section = case["expected_source"], case["expected_section"]
    rank: Optional[int] = None
    for i, p in enumerate(passages, start=1):
        if p.metadata.source == source and p.metadata.section == section:
            rank = i
            break
    on_source = sum(1 for p in passages if p.metadata.source == source)
    return {
        "hit": rank is not None,
        "reciprocal_rank": (1.0 / rank) if rank else 0.0,
        "source_precision": on_source / len(passages) if passages else 0.0,
    }


def groundedness(answer: str, passages: List[RetrievedPassage], question: str) -> Dict[str, Any]:
    """Lexical groundedness: share of the answer's content words found in context or question."""
    body = CITATION_PATTERN.sub(" ", answer)
    answer_tokens = set(_tokens(body))
    if not answer_tokens:
        return {"support": 0.0, "grounded": False}
    support_pool = set(_tokens(question))
    for p in passages:
        support_pool |= set(_tokens(p.content))
    support = len(answer_tokens & support_pool) / len(answer_tokens)
    return {"support": round(support, 3), "grounded": support >= GROUNDED_TOKEN_SUPPORT}


def default_query_fn(question: str, top_k: int) -> Dict[str, Any]:
    """Run the real RAG pipeline, retrying once on transient LLM errors."""
    from app.rag_service import rag_service

    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            return rag_service.query(question, top_k)
        except Exception as err:  # free OpenRouter models rate-limit and flake
            last_err = err
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"LLM call failed: {last_err}")


def retrieval_only_fn(question: str, top_k: int) -> Dict[str, Any]:
    """Retrieval without the LLM, so answer-level metrics are skipped."""
    return {"answer": None, "is_refusal": None, "retrieved_passages": vector_service.retrieve(question, top_k)}


def evaluate_case(case: Dict[str, Any], query_fn: QueryFn, top_k: int) -> Dict[str, Any]:
    """Evaluate a single dataset case and return its per-metric results."""
    result: Dict[str, Any] = {"id": case["id"], "question": case["question"]}
    try:
        out = query_fn(case["question"], top_k)
    except Exception as err:
        return {**result, "error": str(err)}

    passages: List[RetrievedPassage] = out["retrieved_passages"]
    answer: Optional[str] = out.get("answer")
    expects_refusal = case["expected_refusal"]

    if not expects_refusal:
        result["context"] = context_relevance(passages, case)

    if answer is not None:
        result["answer"] = answer
        result["refusal_correct"] = bool(out.get("is_refusal")) == expects_refusal
        if not expects_refusal and not out.get("is_refusal"):
            result["groundedness"] = groundedness(answer, passages, case["question"])
            keywords = case.get("answer_keywords", [])
            if keywords:  # an empty list means "nothing to check", not "all present"
                result["keywords_present"] = all(k.lower() in answer.lower() for k in keywords)
    return result


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-case results into dataset-level scores (None when not measured)."""

    def mean(values: List[float]) -> Optional[float]:
        """Rounded average, or None when the metric was not measured."""
        return round(sum(values) / len(values), 3) if values else None

    ctx = [r["context"] for r in results if "context" in r]
    grounded = [r["groundedness"]["grounded"] for r in results if "groundedness" in r]
    refusals = [r["refusal_correct"] for r in results if "refusal_correct" in r]
    keywords = [r["keywords_present"] for r in results if "keywords_present" in r]
    return {
        "cases": len(results),
        "errors": sum(1 for r in results if "error" in r),
        "hit_rate": mean([float(c["hit"]) for c in ctx]),
        "mrr": mean([c["reciprocal_rank"] for c in ctx]),
        "source_precision": mean([c["source_precision"] for c in ctx]),
        "groundedness": mean([float(g) for g in grounded]),
        "answer_keyword_rate": mean([float(k) for k in keywords]),
        "refusal_accuracy": mean([float(r) for r in refusals]),
    }


def run(dataset_path: Path, query_fn: QueryFn, top_k: int, retrieval_only: bool = False) -> Dict[str, Any]:
    """Evaluate every case in the dataset and build the full report."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    results = [evaluate_case(case, query_fn, top_k) for case in cases]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": None if retrieval_only else settings.openrouter_model,
        "retrieval_only": retrieval_only,
        "top_k": top_k,
        "summary": summarize(results),
        "results": results,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    """A short, committable summary of a report: when, with what, and the scores against their thresholds."""
    summary = report["summary"]
    mode = "retrieval only (no LLM)" if report.get("retrieval_only") else f"full run with `{report.get('model')}`"
    lines = [
        "# RAG evaluation report",
        "",
        f"- Generated: {report.get('generated_at', 'unknown')}",
        f"- Mode: {mode}",
        f"- Cases: {summary['cases']} ({summary['errors']} errors), top_k = {report.get('top_k')}",
        "",
        "| Metric | Score | Threshold |",
        "| --- | --- | --- |",
    ]
    for name in ("hit_rate", "mrr", "source_precision", "groundedness", "answer_keyword_rate", "refusal_accuracy"):
        value = summary.get(name)
        floor = THRESHOLDS.get(name)
        lines.append(f"| {name} | {'not measured' if value is None else value} | {'' if floor is None else floor} |")
    lines += ["", "Cases with errors are counted in `errors` and left out of the scores.", ""]
    return "\n".join(lines)


def print_report(report: Dict[str, Any]) -> None:
    """Print a compact per-case table and the aggregate summary."""
    print(f"\n{'id':<5}{'context':<10}{'grounded':<10}{'refusal':<9}question")
    for r in report["results"]:
        if "error" in r:
            print(f"{r['id']:<5}ERROR: {r['error'][:80]}")
            continue
        ctx = "-" if "context" not in r else ("hit" if r["context"]["hit"] else "MISS")
        gr = "-" if "groundedness" not in r else ("ok" if r["groundedness"]["grounded"] else "LOW")
        rf = "-" if "refusal_correct" not in r else ("ok" if r["refusal_correct"] else "WRONG")
        print(f"{r['id']:<5}{ctx:<10}{gr:<10}{rf:<9}{r['question'][:60]}")
    print("\nSummary:")
    for key, value in report["summary"].items():
        print(f"  {key:<20}{value}")


def failing_metrics(summary: Dict[str, Any]) -> List[str]:
    """Names of measured metrics that fall below their threshold."""
    return [
        name for name, floor in THRESHOLDS.items()
        if summary.get(name) is not None and summary[name] < floor
    ]


def main() -> None:
    """CLI entry point; exits 1 when any measured metric is below its threshold."""
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN, help="Where to write the short Markdown summary.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retrieval-only", action="store_true", help="Skip the LLM; measure retrieval only.")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if vector_service.count() == 0:
        vector_service.index_documents()

    query_fn = retrieval_only_fn if args.retrieval_only else default_query_fn
    report = run(args.dataset, query_fn, args.top_k, retrieval_only=args.retrieval_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(report), encoding="utf-8")

    print_report(report)
    failed = failing_metrics(report["summary"])
    if failed:
        print(f"\nBelow threshold: {', '.join(failed)}")
        sys.exit(1)
    print("\nAll measured metrics meet their thresholds.")


if __name__ == "__main__":
    main()
