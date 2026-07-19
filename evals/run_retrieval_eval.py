"""Golden-set retrieval eval: recall@k and MRR over golden/retrieval.jsonl.

    uv run python -m evals.run_retrieval_eval

Runs against InMemoryRetriever; point it at a real vector-store adapter behind
the same Retriever protocol and the metrics are directly comparable.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.retrieval import Chunk, InMemoryRetriever

GOLDEN_DIR = Path(__file__).parent / "golden"
K = 5


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    corpus = [Chunk(**row) for row in load_jsonl(GOLDEN_DIR / "corpus.jsonl")]
    retriever = InMemoryRetriever(corpus)
    cases = load_jsonl(GOLDEN_DIR / "retrieval.jsonl")

    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    for case in cases:
        relevant = set(case["relevant_ids"])
        hits = retriever.search(case["query"], limit=K)
        hit_ids = [chunk.id for chunk in hits]

        recall = len(relevant & set(hit_ids)) / len(relevant)
        rank = next((i + 1 for i, cid in enumerate(hit_ids) if cid in relevant), None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        recalls.append(recall)
        print(f"[recall@{K}={recall:.2f} rr={reciprocal_ranks[-1]:.2f}] {case['query']}")

    print(
        f"\nmean recall@{K}: {sum(recalls) / len(recalls):.2f}"
        f"  |  MRR: {sum(reciprocal_ranks) / len(reciprocal_ranks):.2f}"
    )


if __name__ == "__main__":
    main()
