"""Generate an answer for every golden question, exactly as the app does, and score what can be
scored automatically: refusals and citations. Writes a CSV for you to score correctness by hand.

Modes:
  end2end  the app's real retrieval (top_k chunks), what users get
  oracle   the evidence chunk is guaranteed to be passage [1], the rest filled from retrieval:
           measures the LLM alone ("can it answer when the right text is there?")

Run (close Streamlit first):
  uv run python scripts/run_answers.py --label base-1b --mode end2end
  uv run python scripts/run_answers.py --label base-1b --mode oracle
"""

import argparse
import csv
import json
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from litrarag.chat import cited_hits, sources_for, start_chat
from litrarag.config import settings
from litrarag.evaluation import GoldenQuestion, contains_evidence, load_golden
from litrarag.schemas import Chunk, SearchHit


def source_name(chunk: Chunk) -> str:
    return re.split(r"[\\/]", str(chunk.metadata.get("source", "")))[-1]


def git_commit() -> str:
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


def load_all_chunks(db: Path) -> list[Chunk]:
    """Every chunk in the keyword index, as LitraRag Chunks (read-only)."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT chunk_id, doc_id, text, page_number, idx, metadata FROM chunks"
        ).fetchall()
    finally:
        conn.close()
    return [
        Chunk(cid, did, text, page, idx, json.loads(meta))
        for cid, did, text, page, idx, meta in rows
    ]


def evidence_chunk(question: GoldenQuestion, chunks: list[Chunk]) -> Chunk | None:
    """The first chunk that contains any of the question's evidence."""
    for chunk in chunks:
        if any(contains_evidence(ev, source_name(chunk), chunk.text) for ev in question.evidence):
            return chunk
    return None


def holds_evidence(question: GoldenQuestion, hit: SearchHit) -> bool:
    return any(
        contains_evidence(ev, source_name(hit.chunk), hit.chunk.text) for ev in question.evidence
    )


@dataclass
class Result:
    id: str
    type: str
    question: str
    reference: str
    answer: str
    answerable: bool
    refused: bool
    evidence_in_context: bool
    cited: list[int]
    citation_ok: bool | None  # None = nothing to check (no citations, or unanswerable)
    ms: float


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", choices=["end2end", "oracle"], default="end2end")
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("eval/answers"))
    args = parser.parse_args()

    questions = load_golden(args.golden)
    chunks = load_all_chunks(settings.sqlite_path) if args.mode == "oracle" else []
    k = settings.top_k
    print(
        f"{len(questions)} questions, mode={args.mode}, model={settings.llm_model}, "
        f"top_k={k}, commit={git_commit()}\n"
    )

    chat = start_chat(settings)  # the app's own retriever + generator
    results: list[Result] = []
    try:
        for q in questions:
            hits = list(chat.retrieve(q.question))
            if args.mode == "oracle" and q.answerable:
                gold = evidence_chunk(q, chunks)
                if gold is not None:  # evidence first, then retrieval fills the rest
                    rest = [h for h in hits if h.chunk.chunk_id != gold.chunk_id]
                    hits = [SearchHit(gold, 1.0, "hybrid"), *rest][:k]

            start = time.perf_counter()
            text = "".join(chat.stream(q.question, hits))
            ms = (time.perf_counter() - start) * 1000

            label, _ = sources_for(text, hits)
            refused = label == ""  # the app's own rule: a refusal shows no sources
            cites = cited_hits(text, hits)
            citation_ok = (
                any(holds_evidence(q, hit) for _, hit in cites) if q.answerable and cites else None
            )
            results.append(
                Result(
                    q.id,
                    q.type,
                    q.question,
                    q.answer,
                    text.strip(),
                    q.answerable,
                    refused,
                    any(holds_evidence(q, h) for h in hits) if q.answerable else False,
                    [n for n, _ in cites],
                    citation_ok,
                    ms,
                )
            )
            mark = "REFUSED" if refused else f"cites {[n for n, _ in cites] or '-'}"
            print(f"{q.id}  {mark:<16} {ms:6.0f} ms  {text.strip()[:70]!r}")
    finally:
        chat.close()

    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    with_evidence = [r for r in answerable if r.evidence_in_context]
    checked = [r for r in answerable if r.citation_ok is not None]

    def pct(part: int, whole: int) -> str:
        return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "-"

    answered = sum(not r.refused for r in answerable)
    answered_with_evidence = sum(not r.refused for r in with_evidence)
    refused_correctly = sum(r.refused for r in unanswerable)
    good_citations = sum(bool(r.citation_ok) for r in checked)

    print("\nSUMMARY (higher is better for every line)")
    print(f"  evidence in context        {pct(len(with_evidence), len(answerable))}")
    print(f"  answered (not refused)     {pct(answered, len(answerable))}")
    print(f"  ...when evidence was there {pct(answered_with_evidence, len(with_evidence))}")
    print(f"  unanswerable refused       {pct(refused_correctly, len(unanswerable))}")
    print(f"  citations hit the evidence {pct(good_citations, len(checked))}")
    print(f"  avg answer time            {sum(r.ms for r in results) / len(results):.0f} ms")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y-%m-%d_%H%M}_{args.label}_{args.mode}"
    meta = {
        "label": args.label,
        "mode": args.mode,
        "model": settings.llm_model,
        "top_k": k,
        "commit": git_commit(),
    }
    (args.out / f"{stem}.json").write_text(
        json.dumps({**meta, "results": [r.__dict__ for r in results]}, indent=2), encoding="utf-8"
    )
    with (args.out / f"{stem}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "type",
                "question",
                "reference",
                "answer",
                "refused",
                "evidence_in_context",
                "score (correct/partly/wrong)",
                "note",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.id,
                    r.type,
                    r.question,
                    r.reference,
                    r.answer,
                    r.refused,
                    r.evidence_in_context,
                    "",
                    "",
                ]
            )
    print(f"\nSaved {args.out / stem}.json and .csv (score the CSV by hand)")


if __name__ == "__main__":
    main()
