"""Compare two eval runs question by question: which ranks moved, and in which direction?

Run:  uv run python scripts/compare_runs.py eval/results/<before>.json eval/results/<after>.json
      uv run python scripts/compare_runs.py <before> <after> --retriever dense
      uv run python scripts/compare_runs.py <file> <file> \
          --retriever hybrid --after-retriever reranked
"""

import argparse
import json
from pathlib import Path

from litrarag.evaluation import load_golden


def show(rank: int | None) -> str:
    return "miss" if rank is None else str(rank)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--retriever", default="hybrid", help="retriever in the BEFORE file")
    parser.add_argument("--after-retriever", help="retriever in the AFTER file (default: same)")
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    args = parser.parse_args()

    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    k = after.get("top_k", 4)
    after_name = args.after_retriever or args.retriever
    for label, run, name in (("before", before, args.retriever), ("after", after, after_name)):
        if name not in run["retrievers"]:
            available = ", ".join(run["retrievers"])
            raise SystemExit(f"No {name!r} in the {label} file; it has: {available}")
    ranks_before = before["retrievers"][args.retriever]["ranks"]
    ranks_after = after["retrievers"][after_name]["ranks"]
    types = {q.id: q.type for q in load_golden(args.golden)}

    print(
        f"{args.retriever} ({before['label']}) -> {after_name} ({after['label']})  (top_k = {k})\n"
    )
    print(f"{'question':<9} {'type':<13} {'before':>6} {'after':>6}  effect")
    moved = 0
    for qid in sorted(ranks_before):
        old, new = ranks_before[qid], ranks_after.get(qid)
        if old == new:
            continue
        moved += 1
        was_in = old is not None and old <= k
        now_in = new is not None and new <= k
        if now_in and not was_in:
            effect = "GAINED: now reaches the LLM"
        elif was_in and not now_in:
            effect = "LOST: no longer reaches the LLM"
        elif (new or 99) < (old or 99):
            effect = "up"
        else:
            effect = "down"
        print(f"{qid:<9} {types.get(qid, '?'):<13} {show(old):>6} {show(new):>6}  {effect}")
    print(f"\n{moved} of {len(ranks_before)} questions changed rank")


if __name__ == "__main__":
    main()
