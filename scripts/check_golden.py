"""Check that every evidence phrase in the golden file really exists in the index.

Run:  uv run python scripts/check_golden.py --db <path to keyword index .db>
Exit code 0 = all good, 1 = something to fix (handy for CI later).
"""

import argparse
import difflib
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from litrarag.evaluation import load_golden, normalize


def load_chunks(db: Path) -> dict[str, list[tuple[int, str]]]:
    """All chunks, grouped by file name: {name: [(page, normalized text), ...]}."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # read-only: can't damage the index
    try:
        rows = conn.execute("SELECT source_path, page_number, text FROM chunks").fetchall()
    finally:
        conn.close()
    by_source: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for source_path, page, text in rows:
        by_source[Path(source_path).name].append((page, normalize(text)))
    return by_source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--db", type=Path, required=True, help="keyword index SQLite file")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"Index not found: {args.db}")

    questions = load_golden(args.golden)
    chunks = load_chunks(args.db)
    print(
        f"{len(questions)} questions, {sum(map(len, chunks.values()))} chunks "
        f"from {len(chunks)} files\n"
    )

    problems = 0
    for q in questions:
        for ev in q.evidence:
            if ev.source not in chunks:
                close = difflib.get_close_matches(ev.source, list(chunks), n=1)
                hint = f"  (did you mean {close[0]!r}?)" if close else ""
                print(f"MISSING FILE  {q.id}: {ev.source!r}{hint}")
                problems += 1
                continue

            phrase = normalize(ev.text)
            pages = sorted({page for page, text in chunks[ev.source] if phrase in text})
            if not pages:
                print(f"NOT FOUND     {q.id}: {ev.text!r} in {ev.source}")
                problems += 1
            elif ev.page not in pages:
                print(f"WRONG PAGE    {q.id}: golden says p{ev.page}, found on p{pages}")
                problems += 1
            else:
                print(f"OK            {q.id}: {ev.source} p{ev.page}")

    print(f"\n{problems} problem(s)" if problems else "\nAll evidence found.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
