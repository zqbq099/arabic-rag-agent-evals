"""Arabic enterprise RAG agent — evidence project.

A small, dependency-free Python implementation of retrieval-augmented
generation over Arabic enterprise documents, with a transparent
plan-and-execute agent, citations, abstention, and an evaluation harness.
"""
from .agent import AgentResult, EnterpriseAgent, safe_calculate
from .evaluate import EvalCase, load_cases, run_evaluation
from .normalize import normalize, tokenize
from .retriever import BM25Retriever, Document, load_documents

__all__ = [
    "AgentResult",
    "BM25Retriever",
    "Document",
    "EnterpriseAgent",
    "EvalCase",
    "load_cases",
    "load_documents",
    "normalize",
    "run_evaluation",
    "safe_calculate",
    "tokenize",
]
