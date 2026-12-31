# LitraRag design decisions

## OCR resolution: `ocr_dpi = 200`
- Benchmark (ocr demo): text unreadable at 8 px, readable at 12 px, accuracy plateaus at ~20 px.
- 10 pt text at 200 DPI ≈ 28 px; 8 pt footnotes ≈ 22 px, both on the plateau.
- 300 DPI would cost ~2.25× the pixels for no accuracy gain.
- Recheck 150 vs 200 with real documents in Phase 5.

## OCR parallelism: `max_workers = 4`
- Benchmark (loader demo, 8 scanned pages):
  1 worker 2291 ms, 2 → 1170 ms, 4 → 812 ms, 6 → 748 ms.
- 4 workers = 2.8× speedup; 6 adds only 8% with 50% more Tesseract processes.
- Limits: batch barrier in `_ocr_pages`, serial rendering (PyMuPDF), CPU cores.
- Phase 5: sliding window instead of batches; test `OMP_THREAD_LIMIT=1`.

## Chunking: `chunk_size = 800`, `chunk_overlap = 100`
- Benchmark (chunker demo, ~313-char paragraphs):
  300 → 300 chunks (+11% stored, cuts mid-paragraph); 500 → 150; 800 → 75; 1200 → 60.
- Chunking takes milliseconds; it matters because it sets the embedder's workload.
- From 500 to 1200, total text stored is ~100%, so embedding compute is similar;
  batching removes most of the per-call difference.
- Overlap only applies when the splitter cuts inside a paragraph.
- 800 ≈ 2 paragraphs: precise retrieval, enough context, 4 chunks fit in 2048 tokens.
- Phase 5: compare 500 / 800 / 1200 on the golden set (retrieval quality).

## Embedding batch size: `embed_batch_size = 16`
- Benchmark (embedder demo, 64 texts × ~650 chars, nomic-embed-text on laptop CPU,
  reversed order, warm-up per batch size):
  64 → 17.8 s, 16 → 18.6 s, 4 → 17.2 s, 1 → 18.6 s, all within ~8% (noise).
- An earlier run in fixed order without per-size warm-up suggested "bigger is slower";
  that was an artifact of the first-request penalty (~2–3 s per new configuration).
- Embedding on CPU is compute-bound: ~3.5 texts/s for ~160-token texts, ~22 texts/s
  for ~10-token texts. Cost scales with total text, not request count.
- 16 is neutral on CPU, suits GPU batching, and limits work lost on a failed request.
- Recheck on Colab GPU, where batching should matter much more.
- Implication: on this laptop, ~3,000 chunks ≈ 14 min. The real levers are the
  embedding cache and GPU, not batching.

## Embedding cache: SQLite, key = hash(model, kind, text)
- Demo (32 texts × ~650 chars, nomic-embed-text, laptop CPU):
  cold 11,416 ms; warm 1 ms; 4 of 32 edited 1,244 ms (only the 4 re-embedded).
- 3,000 chunks with 1% changed: ~15 min without cache → ~9 s with it.
- Keyed by text, not chunk_id, so identical text is never embedded twice.
  Model and kind (document/query) are part of the key.
- Per-page chunking limits the ripple of an edit: shifted chunk boundaries
  stop at the page end, so only that page's chunks miss the cache.
- The cache is a decorator (CachedEmbedder wraps any Embedder); a separate file
  that can always be deleted safely.

## Vector store: Qdrant embedded mode (for now)
- No Docker: saves ~1.5–2 GB RAM on an 8 GB Windows laptop.
- Embedded mode is a pure-Python implementation: exact brute-force search, fine for a
  personal collection; the server (Rust, HNSW index) scales much further.
- Embedded storage allows one process at a time: close the chat app before ingesting.
- Switching is one setting (RAG_QDRANT_MODE=server); only open_qdrant() differs.
- Phase 5 experiment: benchmark embedded vs server (search latency, RAM) on real documents.
- Points store both doc_id (version) and source_path (file): an edited file gets a new
  doc_id, so replacement is by source_path.

## First real ingestion (laptop CPU, Qdrant embedded)
- 4 files (280-page manual, 2 smaller PDFs, 1 text file) → 888 chunks in 254.9 s.
- Embedding ~92% of total (3.7 texts/s, as the benchmark predicted).
  Loading + OCR ~3%, chunking ~0%, Qdrant storing ~3% (~10 ms per chunk).
- Unchanged re-run: 0.1 s for the ingest loop (hash + one lookup per file),
  excluding process startup.
- Biggest remaining lever for first-time ingestion: GPU embedding (Colab).

## Backfill and the shifting bottleneck
- Keyword backfill of 888 cached chunks: 22.2 s (vs 254.9 s first ingestion).
- New bottleneck: embedded Qdrant storing, 14.1 s (~16 ms/chunk), vs FTS5 0.13 s.
- Pipeline now writes only to the store that is missing a document version.
- Strong input for the Phase 5 embedded-vs-server Qdrant benchmark.

## Prompt choice and the limits of llama3.2:1b
- Compared V1, V2, V3 × with/without file-page labels (scripts/compare_prompts.py),
  3 runs each, on two cases: answer from a single short passage, and decline when
  the context lacks the answer.
- Every variant declined correctly (except V1, which echoed a passage label).
- No variant answered from a single short passage: llama3.2:1b over-refuses there.
  With real chunks (~800 chars, 4 passages) it answers in the chat.
- Kept V2 + labels: never hallucinated, answers real questions.
- The single-passage test is marked xfail; expect it to pass with a larger model
  (Colab gemma2:9b), which is the real fix.

## Extraction gap: curved text in posters (found 2026-12-20, Phase 1)

The Eatwell Guide poster prints some guidance along curved arcs. The PDF text
layer stores these as fragments ("2 por / tions / of su / staina / bly"), so
words are broken in the indexed chunk. Keyword search cannot match them and
the embedding loses meaning. Golden question q16 is anchored to an intact
phrase in the same chunk; answer quality will be checked in Phase 5.

Possible fix (later phase): detect garbled text layers (e.g. very short average
"word" length) and send those pages to OCR instead, like the existing
"short text layer counts as scanned" rule.

## Retrieval baseline v1 (2026-12-20, Phase 1)

**Setup:** label `v1-baseline`, commit `af40813`, 28 answerable golden questions,
3,571 chunks from 25 files. Results saved in `eval/results/`.

| Retriever | hit@1 | hit@3 | hit@5 | hit@10 | MRR | ms/question | Misses |
|---|---|---|---|---|---|---|---|
| dense | 0.54 | 0.68 | 0.79 | 0.82 | 0.63 | 71 | q04, q10, q13, q16, q18 |
| keyword | 0.39 | 0.50 | 0.61 | 0.71 | 0.49 | 11 | 8 questions |
| **hybrid** (app default) | 0.50 | 0.64 | **0.82** | **0.93** | 0.62 | 21 | q04, q18 |

**Re-run with the app's real `top_k` (2026-12-21, `v1-baseline-k4`):**
hybrid **hit@4 = 0.79** (dense 0.75, keyword 0.57). All other numbers identical,
so the eval is reproducible. 4 answers sit at rank 5-10: found, but not sent to the LLM.

### Findings

1. **Hybrid finds more, but does not rank better.**
   It has the fewest misses (2), but its MRR (0.62) is the same as dense alone (0.63),
   and its hit@1 is slightly lower.
   → Candidate fix: a reranker (Phase 6).

2. **11% of answers are found, but too low.**
   hit@5 is 0.82 and hit@10 is 0.93: 3 questions have the right chunk at rank 6-10,
   so with `top_k = 5` the LLM never sees it.
   → Candidate fix: reranker, or fusion tuning (Phase 4).

3. **Fusion hurts numeric questions.**
   Dense: numeric hit@5 = 1.00. Hybrid: 0.71.
   Common words ("reps", "sets", "per day") let keyword matches push the answer down.
   RRF gives both retrievers equal weight.
   → Candidate fix: give dense more weight (Phase 4).

4. **Two paraphrase questions beat every retriever.**
   - q04 asks about "lowering a weight"; the book says "eccentric".
   - q18 describes the exercise; the book says "bridge ... short position".

   The embedding model does not bridge these vocabulary gaps.
   → Watch in Phase 2 (embedding model) and Phase 3 (chunking).

### Caveat

With 28 questions, one question is about 3.6 percentage points, and some
question types have only 2-3 questions. Treat per-type numbers as clues,
not proof; trust the overall numbers and patterns that repeat.

## Embedding speed: laptop vs Colab (2026-12-21, Phase 2a)

**Setup:** `scripts/bench_embed.py`, 500 fixed-sample chunks (seed 42),
`nomic-embed-text`, pure embedding (no pipeline, no cache).

| Where | Batch | Chunks/s |
|---|---|---|
| Laptop (CPU) | 16 | 4.7 |
| Laptop (CPU) | 64 | 3.1 |
| Colab T4 via ngrok | 16 | 23.0 |
| **Colab T4 via ngrok** | **64** | **42.6-48.1** |
| Colab T4 via ngrok | 128 | 34.2 |

### Findings

- Colab at batch 64 is about **10x faster** than the laptop:
  ~75 s instead of ~13 min for the full corpus (3,571 chunks).
- Laptop: batch 64 is *slower* than 16 (CPU and 8 GB RAM saturated). Keep 16 locally.
- Colab: batch 64 beats 16 by about 2x (fewer network round trips); 128 is slower again.
- The first timed run in a session is slow (GPU warm-up): an early run showed
  batch 16 at 7.3 chunks/s; re-run second, it was 23.0. The script now warms up
  with a real batch.

**Decision:** ingest on Colab with batch 64; keep local Ollama at batch 16 as fallback.

## Experiment: embeddinggemma vs nomic-embed-text (Phase 2b)

**Rule set before running:** adopt embeddinggemma only if hybrid hit@4 rises by
at least 2 questions (0.79 -> 0.86 or more) and no question answered by v1 is lost.

**Golden set v2 (2026-12-23):** q04 reworded; "eccentric" means the muscle lengthens
under load, not "lowering". Re-run on v2: v1 hit@4 0.79, embeddinggemma 0.75 (both unchanged).
q04 is still missed by every retriever with both models. Decision stands: keep nomic-embed-text.

## Experiment: de-hyphenation (phase 3a)
Keep de-hyphenation if hybrid hit@4 does not drop and no question answered by v1 is lost.

## Experiment 3a: de-hyphenation (2026-12-24, Phase 3)

**Rule set before running:** keep it if hybrid hit@4 does not drop and no question is lost.

Index `data/exp-dehyph/` (nomic on Colab, `RAG_DEHYPHENATE=true`): 3,560 chunks.
Hyphen line breaks 40% -> 0%; all golden evidence still found.

| Hybrid | hit@1 | hit@3 | hit@4 | hit@5 | hit@10 | MRR | Misses |
|---|---|---|---|---|---|---|---|
| v1 (golden v2) | 0.50 | 0.64 | **0.79** | 0.82 | 0.93 | 0.62 | q04, q18 |
| de-hyphenated | 0.50 | 0.61 | **0.79** | 0.82 | 0.93 | 0.61 | q04, q18 |

**Per question (`compare_runs.py`):** q02 7->3 (gained), q05 3->6 (lost),
q03 3->4, q06 9->8. Three of four moves are in the Schoenfeld book, the one
the fix rewrote: the effect is real, not noise. Cleaner text made q02's chunk
stronger, and made q05's competitors stronger too.

**Decision:** keep de-hyphenation (rule met; 40% of chunks now hold real words).
q05 sits just outside the top 4: a reranker candidate. q04 still missed: next, 3b.

## Experiment 3b: header/footer removal (2026-12-24, Phase 3)

**Rule set before running:** keep it if hybrid hit@4 stays at 0.79 or higher
and no question answered by `dehyph` is lost.

Index `data/exp-headers/` (de-hyphenation + `RAG_STRIP_HEADERS=true`).
All golden evidence still found: the rules removed no real content.

| Hybrid | hit@1 | hit@3 | hit@4 | hit@5 | hit@10 | MRR | Misses |
|---|---|---|---|---|---|---|---|
| dehyph (current best) | 0.50 | 0.61 | **0.79** | 0.82 | 0.93 | 0.61 | q04, q18 |
| headers | 0.50 | 0.68 | **0.71** | 0.82 | 0.89 | 0.63 | q04, q06, q18 |

- Keyword search improved (misses 8 -> 6): repeated header words stopped matching everywhere.
- Dense got worse; hybrid hit@4 fell by 2 questions (lost q02, q16, q25; gained q05).
- **Decision: not adopted.** The switch stays in the code, off by default, in case
  it helps once a reranker is in place.

### Key finding: the top 4 is a knife edge
Before this run, q03, q16, q24 and q25 were all at exactly rank 4, and q05 at 6.
Several moves were a single place (q16 4->5, q25 4->5). q16 (Eatwell, one page)
lost its place although its own text did not change at all.
Retrieval finds 89-93% of answers in the top 10; the weak point is ranking them
into the top 4. Next lever: a reranker, not more chunk tweaks.

## Experiment 4a: The reranker adds work to every question, so the rule includes speed:
Adopt the reranker if hit@4 rises to at least 0.86 (+2 questions), no question answered by hybrid is lost, and it adds no more than about 0.5 s per question on the laptop.

## Experiment 5a: prompt V4
Adopt V4 if correct answers rise from 18 to at least 20, wrong answers don't increase (≤ 2), both unanswerable questions are still refused, and citation accuracy stays at 80% or more.

## Experiment 5b: prompt V5, before running
Adopt V5 if correct answers ≥ 20, wrong ≤ 2, both unanswerable questions refused, and citation accuracy ≥ 80%.

## Experiments 5a/5b: prompts V4 and V5 (2026-12-31, Phase 5)

**Rule set before running (both):** adopt if correct >= 20, wrong <= 2,
both unanswerable questions refused, and citation accuracy >= 80%.
Setup: Colab gemma2:9b-instruct-q5_0, temperature 0, top_k 4, end-to-end.
Correctness scored by hand (28 answerable questions).

| | V2 (default) | V4 | V5 |
|---|---|---|---|
| Correct | 18 | 20 | 20 |
| Partly | 5 | 2 | 3 |
| Wrong | **2** | 4 | 3 |
| Honest refusals | 3 | 2 | 2 |
| Unanswerable refused | 2/2 | 2/2 | 2/2 |
| Citations hit evidence | **88%** | 79% | 79% |

- V4 ("own words") fixed incomplete answers but misread q14 ("6-8 portions of
  protein") and invented q18 instead of refusing.
- V5 added "keep numbers exact with what they count" and "refuse if passages are
  only related": q14 improved partly; the refusal rule did not work.
- **Decision: keep V2.** Its quoting style is the most faithful and refuses most
  honestly. V4/V5 stay selectable via `RAG_PROMPT`. No more prompt experiments.
- **Every wrong answer (all prompts) is a question whose evidence retrieval did
  not deliver** (q01, q04, q18). Next lever: retrieval (Phase 6).
