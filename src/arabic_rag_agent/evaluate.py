"""Evaluation harness: retrieval quality, groundedness, abstention, latency.

Metrics reported:
- Recall@k / Hit@k: is a relevant document in the top-k retrieved chunks?
- MRR: mean reciprocal rank of the first relevant document.
- Keyword coverage: share of expected answer keywords present in the answer.
- Citation rate: share of answered questions carrying at least one citation.
- Abstention accuracy: unanswerable questions correctly refused, and
  answerable questions not refused.
- Mean latency per question (milliseconds).
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .agent import EnterpriseAgent
from .normalize import normalize


@dataclass
class EvalCase:
    question: str
    relevant_doc_ids: list[str]
    expected_keywords: list[str]
    answerable: bool = True


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cases.append(
                EvalCase(
                    question=row["question"],
                    relevant_doc_ids=row.get("relevant_doc_ids", []),
                    expected_keywords=row.get("expected_keywords", []),
                    answerable=row.get("answerable", True),
                )
            )
    return cases


def run_evaluation(agent: EnterpriseAgent, cases: list[EvalCase], *, top_k: int = 3) -> dict:
    per_case: list[dict] = []
    latencies_ms: list[float] = []

    for case in cases:
        start = time.perf_counter()
        result = agent.ask(case.question)
        latencies_ms.append((time.perf_counter() - start) * 1000)

        retrieved_doc_ids = [h.chunk.doc_id for h in result.hits]
        rank = None
        for i, doc_id in enumerate(retrieved_doc_ids, start=1):
            if doc_id in case.relevant_doc_ids:
                rank = i
                break

        answer_norm = normalize(result.answer)
        found = [
            kw for kw in case.expected_keywords if normalize(kw) in answer_norm
        ]
        coverage = (
            len(found) / len(case.expected_keywords)
            if case.expected_keywords
            else None
        )

        per_case.append(
            {
                "question": case.question,
                "answerable": case.answerable,
                "abstained": result.abstained,
                "retrieved_doc_ids": retrieved_doc_ids,
                "first_relevant_rank": rank,
                "keyword_coverage": coverage,
                "citations": result.citations,
                "top_score": round(result.hits[0].score, 3) if result.hits else 0.0,
            }
        )

    answerable = [c for c in per_case if c["answerable"]]
    unanswerable = [c for c in per_case if not c["answerable"]]

    hit_at_k = (
        sum(1 for c in answerable if c["first_relevant_rank"] is not None)
        / len(answerable)
        if answerable
        else 0.0
    )
    mrr = (
        sum(
            1.0 / c["first_relevant_rank"]
            for c in answerable
            if c["first_relevant_rank"]
        )
        / len(answerable)
        if answerable
        else 0.0
    )
    coverages = [c["keyword_coverage"] for c in answerable if c["keyword_coverage"] is not None]
    answered = [c for c in answerable if not c["abstained"]]
    citation_rate = (
        sum(1 for c in answered if c["citations"]) / len(answered) if answered else 0.0
    )
    abstention_correct = sum(1 for c in unanswerable if c["abstained"]) + sum(
        1 for c in answerable if not c["abstained"]
    )

    return {
        "cases": len(per_case),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "top_k": top_k,
        "hit_at_k": round(hit_at_k, 4),
        "mrr": round(mrr, 4),
        "mean_keyword_coverage": round(statistics.mean(coverages), 4) if coverages else None,
        "citation_rate": round(citation_rate, 4),
        "abstention_accuracy": round(abstention_correct / len(per_case), 4)
        if per_case
        else 0.0,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
        "per_case": per_case,
    }
