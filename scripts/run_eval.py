"""Measure retrieval quality on the golden set: hit@k and MRR for every retriever.

Run (close Streamlit first: embedded Qdrant allows only one client):
    uv run python scripts/run_eval.py --label v1-baseline
"""

import argparse
import json
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from litrarag.config import settings
from litrarag.evaluation import GoldenQuestion, Scores, first_hit_rank, load_golden, score
from litrarag.schemas import SearchHit
from litrarag.search import open_retrievers

KS = tuple(sorted({1, 3, 5, 10, settings.top_k}))  # always include the app's own top_k
DEPTH = max(KS)  # retrieve 10, so we can see hits below the top 5 too


def source_name(hit: SearchHit) -> str:
    """File name of the chunk's document, e.g. 'Training Splits.pdf'."""
    return Path(str(hit.chunk.metadata.get("source", ""))).name


def git_commit() -> str:
    """Short hash of the code being measured; '-dirty' if there are uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def fmt(s: Scores) -> str:
    hits = "  ".join(f"hit@{k} {v:.2f}" for k, v in s.hit_at.items())
    return f"{hits}  MRR {s.mrr:.2f}  (n={s.questions})"


def evaluate(retriever_name: str, retriever, questions: list[GoldenQuestion]) -> dict:
    """Ask every question, record the rank of the first hit and the time taken."""
    ranks: dict[str, int | None] = {}
    seconds = 0.0
    sources_seen = False
    retriever.retrieve("warm up", DEPTH)  # load models first, so loading time isn't counted
    for q in questions:
        start = time.perf_counter()
        hits = retriever.retrieve(q.question, DEPTH)
        seconds += time.perf_counter() - start
        retrieved = [(source_name(h), h.chunk.text) for h in hits]
        sources_seen = sources_seen or any(name for name, _ in retrieved)
        ranks[q.id] = first_hit_rank(q, retrieved)
    if not sources_seen:
        print(
            f"WARNING [{retriever_name}]: chunks have no 'source' metadata; every result is a miss"
        )

    by_type: dict[str, list[int | None]] = defaultdict(list)
    for q in questions:
        by_type[q.type].append(ranks[q.id])
    return {
        "avg_ms": 1000 * seconds / len(questions),
        "overall": score(list(ranks.values()), KS),
        "by_type": {t: score(r, KS) for t, r in sorted(by_type.items())},
        "ranks": ranks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--label", required=True, help="name for this run, e.g. v1-baseline")
    parser.add_argument("--out", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    questions = [q for q in load_golden(args.golden) if q.answerable]
    print(f"{len(questions)} answerable questions, label={args.label!r}, commit={git_commit()}\n")

    results = {}
    with open_retrievers(settings) as retrievers:
        for name, retriever in retrievers.items():
            results[name] = evaluate(name, retriever, questions)

    for name, r in results.items():
        print(f"=== {name}  ({r['avg_ms']:.0f} ms/question)")
        print(f"  {'overall':<13} {fmt(r['overall'])}")
        for qtype, s in r["by_type"].items():
            print(f"  {qtype:<13} {fmt(s)}")
        misses = [qid for qid, rank in r["ranks"].items() if rank is None]
        print(f"  misses: {', '.join(misses) or 'none'}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = args.out / f"{stamp}_{args.label}.json"
    record = {
        "label": args.label,
        "timestamp": stamp,
        "commit": git_commit(),
        "top_k": settings.top_k,
        "retrievers": {
            name: {
                "avg_ms": r["avg_ms"],
                "overall": asdict(r["overall"]),
                "by_type": {t: asdict(s) for t, s in r["by_type"].items()},
                "ranks": r["ranks"],
            }
            for name, r in results.items()
        },
    }
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
