"""A small plan-and-execute agent over the retriever.

The agent is deliberately transparent: it produces an explicit plan, calls
tools (document search, arithmetic), and answers extractively with
citations. It abstains when retrieval confidence is low instead of
hallucinating. An LLM generator can be plugged in behind
``AnswerGenerator``; the default extractive generator needs no API key,
which keeps this evidence runnable and testable offline.
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field
from typing import Protocol

from .normalize import tokenize
from .retriever import BM25Retriever, Hit

# Below this BM25 score the agent refuses to answer from the corpus.
MIN_CONFIDENCE = 1.0
# The top passage must also cover at least this share of the question's
# content tokens; a single incidental word match is not evidence.
MIN_TOKEN_COVERAGE = 0.25

_ARITHMETIC = re.compile(r"[0-9][0-9\s+\-*/().]*[0-9)]")
_CALC_HINTS = ("احسب", "حساب", "كم يساوي", "الناتج", "calculate")


@dataclass
class Step:
    action: str
    detail: str


@dataclass
class AgentResult:
    question: str
    answer: str
    citations: list[str]
    hits: list[Hit]
    plan: list[Step] = field(default_factory=list)
    abstained: bool = False


class AnswerGenerator(Protocol):
    def generate(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveGenerator:
    """Compose an answer from the retrieved passages, with citations."""

    def generate(self, question: str, hits: list[Hit]) -> str:
        parts = []
        for hit in hits:
            parts.append(f"{hit.chunk.text} [{hit.chunk.chunk_id}]")
        return " ".join(parts)


def safe_calculate(expression: str) -> float:
    """Evaluate a basic arithmetic expression without eval()."""
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.USub: operator.neg,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression element: {ast.dump(node)}")

    return _eval(ast.parse(expression, mode="eval"))


class EnterpriseAgent:
    def __init__(
        self,
        retriever: BM25Retriever,
        generator: AnswerGenerator | None = None,
        *,
        top_k: int = 3,
        min_confidence: float = MIN_CONFIDENCE,
    ):
        self.retriever = retriever
        self.generator = generator or ExtractiveGenerator()
        self.top_k = top_k
        self.min_confidence = min_confidence

    def ask(self, question: str) -> AgentResult:
        plan: list[Step] = [Step("plan", "Classify the request and choose tools")]

        calc = self._maybe_calculate(question, plan)
        if calc is not None:
            return calc

        plan.append(Step("search", f"BM25 search over enterprise documents: {question}"))
        hits = self.retriever.search(question, top_k=self.top_k)
        # Keep only passages close to the best score, so weak incidental
        # matches do not pollute the cited answer.
        if hits:
            hits = [h for h in hits if h.score >= 0.5 * hits[0].score]

        if not hits or hits[0].score < self.min_confidence or not self._covered(question, hits[0]):
            plan.append(Step("abstain", "Retrieval confidence below threshold"))
            return AgentResult(
                question=question,
                answer=(
                    "لا تتوفر في الوثائق المتاحة معلومات كافية للإجابة عن هذا السؤال. "
                    "يرجى مراجعة القسم المختص أو إعادة صياغة السؤال."
                ),
                citations=[],
                hits=hits,
                plan=plan,
                abstained=True,
            )

        plan.append(
            Step("generate", f"Compose cited answer from {len(hits)} passage(s)")
        )
        answer = self.generator.generate(question, hits)
        return AgentResult(
            question=question,
            answer=answer,
            citations=[h.chunk.chunk_id for h in hits],
            hits=hits,
            plan=plan,
            abstained=False,
        )

    @staticmethod
    def _covered(question: str, top_hit: Hit) -> bool:
        query_tokens = set(tokenize(question))
        if not query_tokens:
            return False
        matched = query_tokens & set(top_hit.chunk.tokens)
        return len(matched) / len(query_tokens) >= MIN_TOKEN_COVERAGE

    def _maybe_calculate(self, question: str, plan: list[Step]) -> AgentResult | None:
        if not any(hint in question for hint in _CALC_HINTS):
            return None
        match = _ARITHMETIC.search(question)
        if not match:
            return None
        expression = match.group(0).strip()
        plan.append(Step("calculate", f"Evaluate arithmetic: {expression}"))
        try:
            value = safe_calculate(expression)
        except (ValueError, ZeroDivisionError, SyntaxError):
            return None
        formatted = int(value) if value == int(value) else round(value, 4)
        return AgentResult(
            question=question,
            answer=f"نتيجة الحساب: {expression} = {formatted}",
            citations=[],
            hits=[],
            plan=plan,
            abstained=False,
        )
