"""
Interactive CLI and smoke-test runner for the Redhill Dairy Federation RAG Engine.
Usage:
  .venv/bin/python scripts/run_cli.py
  .venv/bin/python scripts/run_cli.py --smoke-test
"""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.rag_pipeline import RedhillRAGPipeline

SMOKE_QUERIES = [
    ("Q01", "How often is milk fat tested at the collection centre?"),
    ("Q02", "When are payments made to members?"),
    ("Q03", "A sample failed the adulteration test. What happens next?"),
    ("Q04", "Can a member take a feed loan and a cattle-purchase loan together?"),
    ("Q05", "What is the federation's policy on exporting milk powder?"),
    ("Q06", "What was the payment day last year?"),
]


def print_result(result, label: str = ""):
    header = f"[{label}] " if label else ""
    print("\n" + "=" * 72)
    print(f"{header}Question: {result.query}")
    print(
        f"Intent: {result.temporal_intent} | Max Sim: {result.max_similarity:.3f} | "
        f"Model: {result.model_used} | Latency: {result.total_latency_ms} ms"
    )
    print("-" * 72)
    print(f"Answer:\n{result.answer}")
    print("-" * 72)
    print(f"Refusal: {result.is_refusal} ({result.refusal_reason}) | Citation Valid: {result.citation_valid}")
    if result.verification_warning:
        print(f"Warning: {result.verification_warning}")
    if result.citations:
        print("Verified Citations:")
        for cit in result.citations:
            loc = f"Sheet: {cit.sheet_name}" if cit.sheet_name else f"Page {cit.page}"
            status = "ACTIVE" if cit.is_active else "HISTORICAL"
            print(f"  [SOURCE {cit.source_num}] {cit.doc_id} | {cit.section} | {loc} ({status})")
    print("=" * 72)


def run_smoke_test(pipeline: RedhillRAGPipeline):
    print("Running 6 Core Case Study Smoke Tests (Local Ollama)...")
    for qid, qtext in SMOKE_QUERIES:
        res = pipeline.answer(qtext)
        print_result(res, label=qid)


def run_interactive(pipeline: RedhillRAGPipeline):
    print("\nRedhill Cooperative Dairy Federation — Grounded RAG Assistant (Local Ollama)")
    print("Type '/quit' to exit.")
    while True:
        try:
            query = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not query:
            continue
        if query.lower() in {"/quit", "quit", "exit"}:
            break

        res = pipeline.answer(query)
        print_result(res)


def main():
    parser = argparse.ArgumentParser(description="Redhill Dairy RAG CLI")
    parser.add_argument("--smoke-test", action="store_true", help="Run Q01-Q06 core queries and exit.")
    args = parser.parse_args()

    pipeline = RedhillRAGPipeline()
    if args.smoke_test:
        run_smoke_test(pipeline)
    else:
        run_interactive(pipeline)


if __name__ == "__main__":
    main()
