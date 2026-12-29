from collections.abc import Sequence

from litrarag.reranker import RerankingRetriever
from litrarag.schemas import Chunk, SearchHit


def _hit(text: str, rank: int) -> SearchHit:
    chunk = Chunk(f"c{rank}", "d1", text, 1, rank, {"source": "a.pdf", "method": "text"})
    return SearchHit(chunk, 1.0 / rank, "hybrid")


class FakeRetriever:
    """Returns fixed hits and remembers how many it was asked for."""

    def __init__(self, texts: list[str]) -> None:
        self.hits = tuple(_hit(t, i) for i, t in enumerate(texts, start=1))
        self.asked_k: int | None = None

    def retrieve(self, question: str, k: int = 5) -> tuple[SearchHit, ...]:
        self.asked_k = k
        return self.hits[:k]


class FakeReranker:
    """Scores a text by how many times it contains the word 'answer'."""

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [float(t.count("answer")) for t in texts]


def test_reranker_reorders_by_score():
    base = FakeRetriever(["noise", "answer answer", "answer"])
    hits = RerankingRetriever(base, FakeReranker()).retrieve("q", k=3)
    assert [h.chunk.text for h in hits] == ["answer answer", "answer", "noise"]


def test_asks_base_for_candidates_not_just_k():
    base = FakeRetriever(["x"] * 30)
    RerankingRetriever(base, FakeReranker(), candidates=20).retrieve("q", k=4)
    assert base.asked_k == 20


def test_returns_at_most_k():
    base = FakeRetriever(["a", "b", "c", "d", "e"])
    assert len(RerankingRetriever(base, FakeReranker()).retrieve("q", k=2)) == 2


def test_ties_keep_base_order():
    base = FakeRetriever(["first", "second", "third"])
    hits = RerankingRetriever(base, FakeReranker()).retrieve("q", k=3)
    assert [h.chunk.text for h in hits] == ["first", "second", "third"]


def test_hits_are_marked_reranked_with_new_scores():
    base = FakeRetriever(["answer", "noise"])
    hits = RerankingRetriever(base, FakeReranker()).retrieve("q", k=2)
    assert all(h.source == "reranked" for h in hits)
    assert [h.score for h in hits] == [1.0, 0.0]


def test_no_candidates_means_no_hits():
    assert RerankingRetriever(FakeRetriever([]), FakeReranker()).retrieve("q", k=4) == ()
