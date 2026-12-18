# Arabic Enterprise RAG Agent — Evidence Project

A small, honest, runnable Python project built as evidence for a Forward
Deployed Engineer (Agentic Platform) application. It demonstrates, end to
end and with measured results:

- **RAG over Arabic enterprise documents** — normalization, chunking, BM25
  retrieval, cited extractive answers.
- **An agent loop** — explicit plan, tool selection (document search,
  arithmetic), and **abstention** when retrieval confidence is low instead
  of hallucinating.
- **An evaluation harness** — retrieval hit rate, MRR, answer keyword
  coverage, citation rate, abstention accuracy, and latency, measured on a
  labelled question set.

It is deliberately dependency-free (Python 3.10+ standard library only) and
needs **no API key**, so anyone can clone it and reproduce the numbers
below in under a minute.

## The problem

Enterprise customers in Saudi Arabia and the Gulf hold their operating
knowledge in Arabic policy documents: HR leave rules, procurement
thresholds, IT security, maintenance procedures. Staff need answers that
are fast, in Arabic, and **traceable to the source document** — a wrong
number (leave days, approval limits) has real cost. That means retrieval
quality, citations, and knowing when *not* to answer matter more than
fluent generation.

## Architecture

```
question (Arabic)
   │
   ▼
┌─────────────┐   plan: classify → choose tools
│   Agent     │   tools: search | calculate | abstain
└──────┬──────┘
       ▼
┌─────────────┐   Arabic normalization (alef/teh-marbuta unification,
│  Retriever  │   diacritic stripping, stopwords) → sentence chunking
│   (BM25)    │   → Okapi BM25 ranking
└──────┬──────┘
       ▼
┌─────────────┐   extractive answer composed from retrieved passages,
│  Generator  │   every passage cited as [doc-id#chunk]
└─────────────┘
```

Design choices, and what changes at production scale:

| Layer | Here | At enterprise scale |
|---|---|---|
| Retrieval | BM25 implemented directly | Embeddings (e.g. Cohere Embed) + vector store, hybrid with BM25 |
| Generation | Extractive, cited, no LLM | LLM generation constrained to retrieved context, with citation enforcement |
| Confidence | BM25 score threshold → abstain | Calibrated reranker scores + eval-driven thresholds |
| Evaluation | 20 labelled questions, 6 metrics | Larger golden sets per customer, online feedback, regression gates in CI |
| Data | 10 synthetic Arabic policy documents | Customer documents with ACLs, freshness, and PII controls |

The seams are explicit: `BM25Retriever.search()` and the
`AnswerGenerator` protocol are where embeddings and an LLM plug in without
changing the agent or the evaluation harness.

## Data

`data/documents.jsonl` — 10 synthetic but realistic Arabic enterprise
policy documents (HR, procurement, IT security, maintenance, finance,
support SLA, sales discounts, onboarding, data retention). Synthetic on
purpose: no real customer data, no secrets.

`data/eval_questions.jsonl` — 20 labelled questions: 18 answerable (with
relevant document IDs and expected answer keywords, including dialect
paraphrases) and 2 unanswerable,
which the agent must refuse.

## Run it

```bash
cd cohere-evidence
export PYTHONPATH=src

# Ask a question
python3 -m arabic_rag_agent.cli ask "كم مدة الإجازة السنوية بعد خمس سنوات خدمة؟"

# The calculator tool
python3 -m arabic_rag_agent.cli ask "احسب 15 * 300"

# Run the evaluation set
python3 -m arabic_rag_agent.cli eval

# Run the tests
python3 -m unittest discover -s tests -v
```

## Measured results

See `RESULTS.md` for the actual output of the test suite and the
evaluation run on this code and data — no hand-written numbers.

## Honest scope

This is evidence of approach, not a production system. It proves Arabic
text handling, retrieval, agent planning with tools, abstention, and
evaluation discipline in Python. It does not claim enterprise-scale RAG,
fine-tuning, or production LLM deployment experience; the author's
production stack to date is TypeScript/React/NestJS, with this project
closing the Python/RAG/evals gap in a verifiable way.
