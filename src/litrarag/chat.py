"""Chat session: retrieval + generation for the interactive app.

start_chat() is the chat's composition root. It reuses open_retrievers(), so the
stores are built in exactly one place.
"""

import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import ExitStack

from litrarag.config import Settings
from litrarag.generator import LangChainGenerator
from litrarag.prompts import PROMPTS
from litrarag.protocols import Generator, Retriever
from litrarag.schemas import SearchHit
from litrarag.search import open_retrievers

_CITATION = re.compile(r"\[(\d+)\]")
_QUOTES = "\"'“”‘’"
_REFUSALS = ("could not find", "couldn't find")


def cited_hits(text: str, hits: Sequence[SearchHit]) -> list[tuple[int, SearchHit]]:
    """The passages an answer actually cites, in citation order, without repeats. Pure."""
    numbers: list[int] = []
    for match in _CITATION.finditer(text):
        n = int(match.group(1))
        if 1 <= n <= len(hits) and n not in numbers:  # ignore invented numbers like [9]
            numbers.append(n)
    return [(n, hits[n - 1]) for n in numbers]


def clean_question(text: str) -> str:
    """Trim spaces and one pair of wrapping quotes. Inner quotes are kept. Pure."""
    text = text.strip()
    if len(text) >= 2 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return text


def sources_for(text: str, hits: Sequence[SearchHit]) -> tuple[str, list[tuple[int, SearchHit]]]:
    """Which sources to show, and under what label. Pure.

    Cited passages when the answer cites any; nothing when it declines;
    otherwise every retrieved passage, labelled honestly as 'retrieved'.
    """
    cited = cited_hits(text, hits)
    if cited:
        return "Cited sources", cited
    if any(refusal in text.lower() for refusal in _REFUSALS):
        return "", []
    return "Retrieved passages", list(enumerate(hits, start=1))


class Chat:
    """A retriever and a generator for one app. Safe to share between threads."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        *,
        top_k: int,
        resources: ExitStack | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self._resources = resources or ExitStack()
        self._lock = threading.Lock()

    def retrieve(self, question: str) -> tuple[SearchHit, ...]:
        with self._lock:  # one search at a time: the stores share single connections
            return self.retriever.retrieve(question, self.top_k)

    def stream(self, question: str, hits: Sequence[SearchHit]) -> Iterator[str]:
        return self.generator.stream(question, hits)

    def close(self) -> None:
        self._resources.close()


def start_chat(settings: Settings) -> Chat:
    """Build the chat from settings. The stores stay open until close() is called."""
    resources = ExitStack()
    try:
        retrievers = resources.enter_context(open_retrievers(settings))
        generator = LangChainGenerator(
            settings.llm_model,
            base_url=settings.llm_url,
            num_ctx=settings.limits.llm_num_ctx,
            keep_alive=settings.limits.ollama_keep_alive,
            max_tokens=settings.limits.llm_max_tokens,
            temperature=settings.limits.llm_temperature,
            prompt=PROMPTS[settings.prompt],
        )
    except BaseException:
        resources.close()  # if anything fails, release what was already opened
        raise
    # The reranked retriever exists only when RAG_RERANK is on; otherwise use hybrid
    best = retrievers.get("reranked", retrievers["hybrid"])
    return Chat(best, generator, top_k=settings.top_k, resources=resources)
