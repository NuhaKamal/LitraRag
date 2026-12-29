"""Reranker stage: reorder retrieved chunks by reading the question and each chunk together.

FastEmbed's ONNX cross-encoder does the scoring INSIDE this adapter (no PyTorch needed).
RerankingRetriever wraps ANY retriever and is itself a Retriever (the composite pattern).
"""

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

from litrarag.logging_setup import get_logger
from litrarag.protocols import Reranker, Retriever
from litrarag.schemas import SearchHit

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

log = get_logger(__name__)

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class FastEmbedReranker:
    """Cross-encoder reranker on the CPU. The model loads on first use, not at startup."""

    def __init__(self, model: str = DEFAULT_RERANK_MODEL) -> None:
        self.model_name = model
        self._encoder: TextCrossEncoder | None = None

    def _load(self) -> "TextCrossEncoder":
        if self._encoder is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            start = time.perf_counter()
            self._encoder = TextCrossEncoder(model_name=self.model_name)
            log.info("Loaded reranker %s in %.1f s", self.model_name, time.perf_counter() - start)
        return self._encoder

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text: higher = answers the question better."""
        if not texts:
            return []
        return [float(s) for s in self._load().rerank(question, list(texts))]


class RerankingRetriever:
    """Fetch candidates from another retriever, then reorder them with a reranker."""

    def __init__(self, base: Retriever, reranker: Reranker, *, candidates: int = 20) -> None:
        self.base = base
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(self, question: str, k: int = 5) -> tuple[SearchHit, ...]:
        start = time.perf_counter()
        hits = self.base.retrieve(question, max(k, self.candidates))
        scores = self.reranker.score(question, [hit.chunk.text for hit in hits])

        # sorted() is stable: equal scores keep the base retriever's order
        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
        reranked = tuple(SearchHit(hits[i].chunk, scores[i], "reranked") for i in order[:k])
        log.debug(
            "Reranked %d candidates -> %d hits in %.1f ms",
            len(hits),
            len(reranked),
            (time.perf_counter() - start) * 1000,
        )
        return reranked


def _demo() -> None:
    """Score a question against three passages and time it."""
    from litrarag.logging_setup import setup_logging

    setup_logging("INFO")
    question = (
        "Can my muscles handle more weight while they lengthen under load than while they shorten?"
    )
    passages = [
        "Compound sets combine single-joint and multi-joint exercises.",
        "Eccentric actions, in which activated muscles are forcibly lengthened, afford the "
        "ability to use maximal loads that are 20% to 40% greater than concentric actions.",
        "Anaerobic glycolysis is dominant during exercise lasting 15 to 120 seconds.",
    ]
    reranker = FastEmbedReranker()
    start = time.perf_counter()
    scores = reranker.score(question, passages)
    log.info("Scored %d passages in %.0f ms", len(passages), (time.perf_counter() - start) * 1000)
    for score, passage in sorted(zip(scores, passages, strict=True), reverse=True):
        log.info("%7.2f  %s", score, passage[:70])


if __name__ == "__main__":
    _demo()
