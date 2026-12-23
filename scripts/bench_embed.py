"""Benchmark pure embedding speed: real chunk texts -> Ollama /api/embed.

No pipeline, no cache, nothing saved. Only the embedding is timed.

Run:
  uv run python scripts/bench_embed.py --url http://localhost:11434
  uv run python scripts/bench_embed.py --url https://<your-domain> --batch 64 16 128
"""

import argparse
import random
import sqlite3
import time
from pathlib import Path

import httpx

WARMUP_BATCH = 64


def load_texts(db: Path, n: int, seed: int = 42) -> list[str]:
    """A fixed random sample of n chunk texts, with nomic's document prefix."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = [t for (t,) in conn.execute("SELECT text FROM chunks")]
    finally:
        conn.close()
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    return [f"search_document: {t}" for t in sample]


def embed_all(client: httpx.Client, url: str, model: str, texts: list[str], batch: int) -> float:
    """Embed every text in batches; return the seconds it took."""
    start = time.perf_counter()
    for i in range(0, len(texts), batch):
        r = client.post(f"{url}/api/embed", json={"model": model, "input": texts[i : i + batch]})
        r.raise_for_status()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Ollama address, local or ngrok")
    parser.add_argument("--model", default="nomic-embed-text")
    parser.add_argument("--db", type=Path, default=Path("data/litrarag.db"))
    parser.add_argument("--n", type=int, default=500, help="how many chunks to embed")
    parser.add_argument("--batch", type=int, nargs="+", default=[16], help="batch sizes to try")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    if not args.db.exists():
        raise SystemExit(f"Index not found: {args.db}")

    texts = load_texts(args.db, args.n)
    avg_chars = sum(map(len, texts)) / len(texts)
    print(f"{len(texts)} chunks (avg {avg_chars:.0f} chars), model={args.model}, url={url}\n")

    with httpx.Client(timeout=300) as client:
        # Warm-up: one real batch, untimed, so the first measured run isn't penalised
        client.post(
            f"{url}/api/embed", json={"model": args.model, "input": texts[:WARMUP_BATCH]}
        ).raise_for_status()

        for batch in args.batch:
            secs = embed_all(client, url, args.model, texts, batch)
            print(f"batch {batch:>4}: {secs:6.1f} s  = {len(texts) / secs:6.1f} chunks/s")


if __name__ == "__main__":
    main()
