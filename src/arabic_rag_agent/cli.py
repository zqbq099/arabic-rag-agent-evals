"""Command-line entry point.

Usage:
    python -m arabic_rag_agent.cli ask "كم مدة الإجازة السنوية؟"
    python -m arabic_rag_agent.cli eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import EnterpriseAgent
from .evaluate import load_cases, run_evaluation
from .retriever import BM25Retriever, load_documents

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = ROOT / "data" / "documents.jsonl"
DEFAULT_CASES = ROOT / "data" / "eval_questions.jsonl"


def build_agent(docs_path: Path = DEFAULT_DOCS) -> EnterpriseAgent:
    return EnterpriseAgent(BM25Retriever(load_documents(docs_path)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arabic enterprise RAG agent")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a question over the documents")
    ask.add_argument("question")

    sub.add_parser("eval", help="Run the evaluation set and print metrics as JSON")

    args = parser.parse_args(argv)
    agent = build_agent()

    if args.command == "ask":
        result = agent.ask(args.question)
        print("Plan:")
        for step in result.plan:
            print(f"  - {step.action}: {step.detail}")
        print("\nAnswer:")
        print(result.answer)
        if result.citations:
            print("\nCitations:", ", ".join(result.citations))
        return 0

    report = run_evaluation(agent, load_cases(DEFAULT_CASES))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
