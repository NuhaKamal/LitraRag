# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]
### Added
- Golden evaluation set (30 questions) with evidence checker
- Retrieval evaluation (`scripts/run_eval.py`): hit@k and MRR per retriever and question type
- v1 baseline: hybrid hit@5 0.82, hit@10 0.93, MRR 0.62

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
- Streamlit chat UI, central config (.env), logging with timing
- 157 tests, pre-commit hooks (ruff, pyright, pytest)

### Known limitations
- `llama3.2:1b` refuses when the context is a single short passage (see docs/decisions.md)
