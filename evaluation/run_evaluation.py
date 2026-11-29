"""
Automated 30-question evaluation harness for Case Study 86.
Scores retrieval hit rate, unanswerable refusal accuracy, citation validity,
citation match accuracy, and temporal version accuracy using local Ollama.
Exports:
  - evaluation/results/eval_report.json
  - evaluation/results/eval_sheet.csv
"""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import settings
from src.rag_pipeline import RedhillRAGPipeline


def check_retrieval_hit(retrieved_chunks, expected_citations: list[dict]) -> bool:
    """True if at least one expected (document, page) appears in retrieved chunks."""
    if not expected_citations:
        return True
    retrieved_pairs = {(c.metadata.get("doc_id"), int(c.metadata.get("page", 1))) for c in retrieved_chunks}
    for exp in expected_citations:
        if (exp["document"], int(exp["page"])) in retrieved_pairs:
            return True
    return False


def check_citation_match(citations, expected_citations: list[dict]) -> bool:
    """True if the verified answer citations include at least one expected (document, page)."""
    if not expected_citations:
        return True
    cited_pairs = {(c.doc_id, int(c.page)) for c in citations}
    for exp in expected_citations:
        if (exp["document"], int(exp["page"])) in cited_pairs:
            return True
    return False


def run_eval(limit: int | None = None):
    with open(settings.eval_dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    cases = dataset["test_cases"][:limit] if limit else dataset["test_cases"]
    pipeline = RedhillRAGPipeline()

    rows = []
    for case in cases:
        qid = case["id"]
        print(f"Evaluating {qid} ({case['category']}): {case['question']}")
        res = pipeline.answer(case["question"])

        is_unans = bool(case["is_unanswerable"])
        exp_cits = case.get("expected_citations", [])

        retrieval_hit = check_retrieval_hit(res.retrieved_chunks, exp_cits) if not is_unans else None
        citation_match = check_citation_match(res.citations, exp_cits) if not is_unans else None

        if is_unans:
            outcome_pass = res.is_refusal
            failure_cause = "" if outcome_pass else "false_answer_on_unanswerable"
        else:
            if res.is_refusal:
                outcome_pass = False
                failure_cause = "false_refusal"
            elif not res.citation_valid:
                outcome_pass = False
                failure_cause = "invalid_or_missing_citation"
            elif not retrieval_hit:
                outcome_pass = False
                failure_cause = "retrieval_miss"
            elif not citation_match:
                outcome_pass = False
                failure_cause = "wrong_source_cited"
            else:
                outcome_pass = True
                failure_cause = ""

        cited_str = "; ".join(f"{c.doc_id} ({c.section}, p.{c.page})" for c in res.citations)
        expected_str = "; ".join(f"{c['document']} ({c['section']}, p.{c['page']})" for c in exp_cits)

        rows.append({
            "id": qid,
            "category": case["category"],
            "question": case["question"],
            "is_unanswerable": is_unans,
            "target_version": case.get("target_version", "any"),
            "detected_intent": res.temporal_intent,
            "max_similarity": res.max_similarity,
            "is_refusal": res.is_refusal,
            "refusal_reason": res.refusal_reason or "",
            "citation_valid": res.citation_valid,
            "retrieval_hit": retrieval_hit,
            "citation_match": citation_match,
            "outcome_pass": outcome_pass,
            "failure_cause": failure_cause,
            "model_used": res.model_used,
            "latency_ms": res.total_latency_ms,
            "expected_citations": expected_str,
            "actual_citations": cited_str,
            "answer": res.answer,
        })

    df = pd.DataFrame(rows)
    answerable_df = df[~df["is_unanswerable"]]
    unanswerable_df = df[df["is_unanswerable"]]
    versioned_df = df[df["target_version"].isin(["latest", "historical"])]

    metrics = {
        "total_questions": int(len(df)),
        "overall_pass_rate": round(float(df["outcome_pass"].mean()) * 100, 1),
        "answerable_count": int(len(answerable_df)),
        "retrieval_hit_rate_pct": round(float(answerable_df["retrieval_hit"].mean()) * 100, 1) if len(answerable_df) else 0.0,
        "citation_validity_rate_pct": round(float(df["citation_valid"].mean()) * 100, 1),
        "citation_match_rate_pct": round(float(answerable_df["citation_match"].mean()) * 100, 1) if len(answerable_df) else 0.0,
        "unanswerable_count": int(len(unanswerable_df)),
        "refusal_accuracy_pct": round(float(unanswerable_df["is_refusal"].mean()) * 100, 1) if len(unanswerable_df) else 0.0,
        "versioned_count": int(len(versioned_df)),
        "versioned_pass_rate_pct": round(float(versioned_df["outcome_pass"].mean()) * 100, 1) if len(versioned_df) else 0.0,
        "avg_latency_ms": round(float(df["latency_ms"].mean()), 1),
        "failure_breakdown": df[df["failure_cause"] != ""]["failure_cause"].value_counts().to_dict(),
    }

    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = settings.eval_results_dir / "eval_sheet.csv"
    json_path = settings.eval_results_dir / "eval_report.json"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "results": rows}, f, indent=2)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved test sheet to: {csv_path}")
    print(f"Saved JSON report to: {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 30-question RAG evaluation for Case Study 86.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of test cases.")
    args = parser.parse_args()
    run_eval(limit=args.limit)
