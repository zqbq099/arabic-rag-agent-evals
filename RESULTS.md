# Measured Results

Actual output from running this code on 2026-12-18 (Python 3.12).
Reproduce with:

```bash
export PYTHONPATH=src
python3 -m unittest discover -s tests -v
python3 -m arabic_rag_agent.cli eval
```

## Tests

12 tests, all passing (`Ran 12 tests ... OK`): Arabic normalization,
tokenization, BM25 ranking, cited grounded answers, abstention on
unanswerable questions, calculator tool, plan recording, safe arithmetic
(including rejection of code injection), and evaluation-metric thresholds.

## Evaluation (20 labelled questions: 18 answerable, 2 unanswerable)

| Metric | Result |
|---|---|
| Hit@3 (relevant document in top 3) | 0.9444 |
| MRR (mean reciprocal rank) | 0.9444 |
| Mean expected-keyword coverage in answers | 0.8889 |
| Citation rate on answered questions | 1.0000 |
| Abstention accuracy (refuse unanswerable, answer answerable) | 0.9000 |
| Mean latency per question | ~0.07 ms |

## Known failure, kept visible

One dialect paraphrase fails: «وش الحد اللي بعده لازم آخذ عروض من أكثر من
مورد» (procurement threshold) retrieves the wrong documents and the agent
abstains rather than guessing. Lexical BM25 cannot bridge that paraphrase;
embeddings are the fix, which is exactly the production upgrade path in
the README. The failure is reported, not hidden, because the evaluation
set exists to find such cases.

## Caveat

The corpus (10 documents) and question set (20) are small and synthetic.
These numbers demonstrate the pipeline and the evaluation discipline;
they are not a claim about performance on a real enterprise corpus.
