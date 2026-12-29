# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.4.0] - 2026-12-29

### Added
- Optional cross-encoder reranker (`RAG_RERANK`, off by default): FastEmbed ONNX model
  on the CPU, re-reading hybrid's top 20 (`src/litrarag/reranker.py`)
- `Reranker` Protocol, so other reranker models can be swapped in
- `compare_runs.py --after-retriever`: compare two retrievers from the same run
- `run_eval.py` warms up each retriever before timing
- New dependency: `fastembed`

### Experiments
- MiniLM reranker: hit@3 0.61 -> 0.79, MRR 0.61 -> 0.67, but hit@4 unchanged (0.79)
  and +0.56 s per question; not adopted (see docs/decisions.md)

## [1.3.0] - 2026-12-24

### Added
- De-hyphenation in the chunker: words broken across lines are joined when the
  whole word appears in the same document (40% of chunks repaired)
- Optional header/footer/page-number/watermark removal (`RAG_STRIP_HEADERS`, off by default)
- Tools: `chunk_health.py` (text quality report), `compare_runs.py` (per-question rank changes)
- `run_eval.py` marks results from uncommitted code as `-dirty`

### Changed
- De-hyphenation on by default; main index rebuilt (3,560 chunks)
- `check_golden.py` checks the main index by default

### Experiments
- Header removal: hybrid hit@4 0.79 -> 0.71, not adopted (see docs/decisions.md)
- Finding: many answers sit at rank 3-6, so the top-4 boundary is fragile; reranker next

## [1.2.0] - 2026-12-23

### Added
- Embedding speed benchmark (`scripts/bench_embed.py`): Colab T4 ~10x faster than laptop
- Run any configuration through an env file (`uv run --env-file ...`); experiments use separate indexes
- `run_eval.py` reports hit@top_k (the app's real top_k = 4)
- embeddinggemma task prefixes in the embedder

### Changed
- Golden set v2: q04 reworded for accuracy (eccentric = lengthening under load)

### Experiments
- embeddinggemma vs nomic-embed-text: hybrid hit@4 0.75 vs 0.79; kept nomic (see docs/decisions.md)

## [1.1.0] - 2026-12-20

### Added
- Golden evaluation set (30 questions, 6 question types) with evidence checker (`scripts/check_golden.py`)
- Retrieval evaluation (`scripts/run_eval.py`): hit@k and MRR per retriever and question type
- v1 baseline: hybrid hit@5 0.82, hit@10 0.93, MRR 0.62 (see docs/decisions.md)

## [1.0.0] - 2026-12-17

First complete version: a local RAG system that runs on an 8 GB laptop.

### Added
- Document loading for text, images and PDFs; OCR (Tesseract) only for scanned pages, run in parallel
- Chunking with overlap, deterministic chunk IDs and page numbers
- Embeddings via Ollama with model-specific document/query prefixes and batching
- Embedding cache in SQLite (re-runs embed only new text)
- Keyword search with SQLite FTS5 and dense search with Qdrant (embedded mode)
- Hybrid retrieval with Reciprocal Rank Fusion (RRF)
- Answer generation with LangChain prompt templates, numbered citations and refusal when the context lacks the answer
- Incremental ingestion: unchanged files are skipped, edited files replace their old chunks
- Streamlit chat UI, central config (`RAG_*` environment variables), logging with timing
- 157 tests, pre-commit hooks (ruff, pyright, pytest)

### Known limitations
- `llama3.2:1b` refuses when the context is a single short passage (see docs/decisions.md)
