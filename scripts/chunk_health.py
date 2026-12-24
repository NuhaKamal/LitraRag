"""Chunk health report: how common are broken words and repeated page headers?

Reads every chunk from the keyword index (read-only) and counts two problems:
  1. Words broken across lines with a hyphen ("eccen-\\ntric").
  2. Short lines repeated on many pages of the same file (headers, footers).

Run:  uv run python scripts/chunk_health.py
      uv run python scripts/chunk_health.py --db data/litrarag.db --top 8
"""

import argparse
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

# a letter, a hyphen, a line break, then a lowercase letter: "eccen-\ntric"
HYPHEN_BREAK = re.compile(r"([A-Za-z]+)-\n([a-z]+)")
WORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def load_chunks(db: Path) -> list[tuple[str, int, str]]:
    """All chunks as (file name, page, text)."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT source_path, page_number, text FROM chunks").fetchall()
    finally:
        conn.close()
    # split on both separators, so Windows paths work on any machine
    return [(re.split(r"[\\/]", src)[-1], page, text) for src, page, text in rows]


def hyphen_report(chunks: list[tuple[str, int, str]], top: int) -> None:
    """How many chunks have hyphen line breaks, and should they be joined?"""
    # Every word as it appears in the corpus, to judge each break:
    # "phenomenon" exists whole -> the break split a word; "multi-joint" exists -> real hyphen.
    vocabulary = Counter(w.lower() for _, _, text in chunks for w in WORD.findall(text))

    affected: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for name, _, text in chunks:
        breaks = HYPHEN_BREAK.findall(text)
        if not breaks:
            continue
        affected[name] += 1
        for left, right in breaks:
            joined, hyphenated = (left + right).lower(), f"{left}-{right}".lower()
            if vocabulary[joined] > 0:
                verdict = "join (word exists whole)"
            elif vocabulary[hyphenated] > 0:
                verdict = "keep hyphen (compound exists)"
            else:
                verdict = "unknown"
            verdicts[verdict] += 1
            example = f"{left}-|{right}"
            if len(examples[verdict]) < 6 and example not in examples[verdict]:
                examples[verdict].append(example)

    total = len(chunks)
    n = sum(affected.values())
    print(f"1. HYPHEN LINE BREAKS: {n} of {total} chunks ({100 * n / total:.0f}%)")
    for verdict, count in verdicts.most_common():
        print(f"   {count:>5}  {verdict:<30} e.g. {', '.join(examples[verdict])}")
    print("   Most affected files:")
    for name, count in affected.most_common(top):
        print(f"   {count:>5}  {name}")
    print()


def header_report(chunks: list[tuple[str, int, str]], top: int) -> None:
    """Short lines that repeat on many pages of the same file: likely headers or footers."""
    pages_per_file: dict[str, set[int]] = defaultdict(set)
    pages_per_line: dict[tuple[str, str], set[int]] = defaultdict(set)
    for name, page, text in chunks:
        pages_per_file[name].add(page)
        for line in text.split("\n"):
            line = line.strip()
            if line and len(line) <= 60 and not line.isdigit():
                pages_per_line[(name, line)].add(page)

    repeated: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (name, line), pages in pages_per_line.items():
        n_pages = len(pages_per_file[name])
        if n_pages >= 5 and len(pages) >= max(5, 0.2 * n_pages):
            repeated[name].append((len(pages), line))

    page_number_lines = sum(
        1 for _, _, text in chunks for line in text.split("\n") if line.strip().isdigit()
    )
    header_lines = {name: {line for _, line in lines} for name, lines in repeated.items()}
    noisy_chunks = sum(
        1
        for name, _, text in chunks
        if any(line.strip() in header_lines.get(name, set()) for line in text.split("\n"))
    )

    print(
        f"2. REPEATED HEADER/FOOTER LINES: found in {len(repeated)} files, "
        f"{noisy_chunks} of {len(chunks)} chunks ({100 * noisy_chunks / len(chunks):.0f}%)"
    )
    print(f"   Lines that are only a number (page numbers?): {page_number_lines}")
    ranked = sorted(repeated.items(), key=lambda kv: -sum(c for c, _ in kv[1]))
    for name, lines in ranked[:top]:
        print(f"   {name}  ({len(pages_per_file[name])} pages)")
        for count, line in sorted(lines, reverse=True)[:3]:
            print(f"      on {count:>3} pages: {line!r}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/litrarag.db"))
    parser.add_argument("--top", type=int, default=5, help="how many files to list")
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"Index not found: {args.db}")

    chunks = load_chunks(args.db)
    avg = sum(len(t) for _, _, t in chunks) / len(chunks)
    print(
        f"{len(chunks)} chunks from {len({n for n, _, _ in chunks})} files, avg {avg:.0f} chars\n"
    )
    hyphen_report(chunks, args.top)
    header_report(chunks, args.top)


if __name__ == "__main__":
    main()
