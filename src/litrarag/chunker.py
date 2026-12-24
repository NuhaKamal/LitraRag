"""Chunker stage: Document -> Chunks.

LangChain's RecursiveCharacterTextSplitter does the splitting INSIDE this adapter.
Callers only ever see LitraRag's own Chunk schema.
"""

import re
import time
from collections import Counter
from collections.abc import Iterable
from collections.abc import Set as AbstractSet

from langchain_text_splitters import RecursiveCharacterTextSplitter

from litrarag.logging_setup import get_logger
from litrarag.schemas import Chunk, Document, stable_id

log = get_logger(__name__)

_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")
# a word, a hyphen, a line break, then a lowercase continuation: "eccen-\ntric"
_HYPHEN_BREAK = re.compile(r"([A-Za-z]+)-\n([a-z]+)")
_WORDS = re.compile(r"[A-Za-z]+")
# Page furniture (headers, footers, page numbers, watermarks): see find_page_furniture()
EDGE_LINES = 3  # a page's top and bottom: where headers, footers and page numbers sit
MIN_PAGE_LINES = 10  # shorter pages (slides, posters) have no reliable top and bottom
MIN_HEADER_PAGES = 5  # an edge line repeated on this many pages is a header or footer
WATERMARK_SHARE = 0.5  # a line anywhere on half the pages (or more) is a watermark
MIN_WATERMARK_PAGES = 10  # ...judged only in documents with this many pages


def normalize_text(text: str) -> str:
    """Clean extracted text: one space between words, at most one blank line. Pure."""
    text = text.replace("\r\n", "\n")
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    text = "\n".join(lines)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def document_vocabulary(texts: Iterable[str]) -> frozenset[str]:
    """Every word in a document, lowercased: the evidence for joining broken words. Pure."""
    return frozenset(word.lower() for text in texts for word in _WORDS.findall(text))


def join_broken_words(text: str, vocabulary: AbstractSet[str]) -> tuple[str, int]:
    """Repair words split across lines with a hyphen. Pure.

    "eccen-\\ntric" -> "eccentric" when "eccentric" appears whole in the document.
    Otherwise only the line break goes and the hyphen stays:
    "knee-\\ndominant" -> "knee-dominant". Returns the new text and how many were joined.
    """
    joined = 0

    def repair(match: re.Match[str]) -> str:
        nonlocal joined
        left, right = match.group(1), match.group(2)
        if (left + right).lower() in vocabulary:
            joined += 1
            return left + right
        return f"{left}-{right}"

    return _HYPHEN_BREAK.sub(repair, text), joined


def _edge_indices(lines: list[str]) -> set[int]:
    """Positions of the first and last EDGE_LINES non-empty lines; none on short pages. Pure."""
    filled = [i for i, line in enumerate(lines) if line]
    if len(filled) < MIN_PAGE_LINES:
        return set()
    return set(filled[:EDGE_LINES] + filled[-EDGE_LINES:])


def _is_wordy(line: str) -> bool:
    """3+ characters with a letter: stray symbols ("m", ">", "=") and bullets never qualify."""
    return len(line) >= 3 and any(c.isalpha() for c in line)


def find_page_furniture(texts: list[str]) -> tuple[frozenset[str], frozenset[str]]:
    """Find a document's (headers/footers, watermarks) by how lines repeat across pages. Pure.

    - header/footer: at a page's top or bottom on at least MIN_HEADER_PAGES pages
    - watermark: anywhere on at least half the pages of a document of 10+ pages
    """
    at_edges: Counter[str] = Counter()
    anywhere: Counter[str] = Counter()
    for text in texts:
        lines = text.split("\n")
        at_edges.update({lines[i] for i in _edge_indices(lines) if _is_wordy(lines[i])})
        anywhere.update({line for line in lines if _is_wordy(line)})

    headers = frozenset(line for line, n in at_edges.items() if n >= MIN_HEADER_PAGES)
    watermarks: frozenset[str] = frozenset()
    if len(texts) >= MIN_WATERMARK_PAGES:
        cutoff = WATERMARK_SHARE * len(texts)
        watermarks = frozenset(line for line, n in anywhere.items() if n >= cutoff)
    return headers, watermarks


def strip_page_furniture(
    text: str, headers: AbstractSet[str], watermarks: AbstractSet[str]
) -> tuple[str, int]:
    """Remove page furniture from one page. Pure.

    At the top and bottom: known headers/footers and bare page numbers ("145").
    Anywhere: watermarks. The same header words mid-page are content, so they stay.
    Returns the new text and how many lines were removed.
    """
    lines = text.split("\n")
    edges = _edge_indices(lines)
    drop = {
        i
        for i, line in enumerate(lines)
        if line in watermarks or (i in edges and (line in headers or line.isdigit()))
    }
    kept = [line for i, line in enumerate(lines) if i not in drop]
    return _BLANK_LINES.sub("\n\n", "\n".join(kept)).strip(), len(drop)


class LangChainChunker:
    """Chunker that splits each page at paragraph, line, then word boundaries."""

    def __init__(
        self,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        dehyphenate: bool = False,
        strip_headers: bool = False,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.dehyphenate = dehyphenate
        self.strip_headers = strip_headers
        # Built once and reused for every document
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def split(self, doc: Document) -> tuple[Chunk, ...]:
        start = time.perf_counter()
        source = doc.metadata.get("file_name", doc.source_path)
        chunks: list[Chunk] = []

        texts = [normalize_text(page.text) for page in doc.pages]
        # Furniture is found across the whole document: one page alone can't tell
        removed_total = 0
        if self.strip_headers:
            headers, watermarks = find_page_furniture(texts)
            stripped = [strip_page_furniture(text, headers, watermarks) for text in texts]
            texts = [text for text, _ in stripped]
            removed_total = sum(removed for _, removed in stripped)
        # The whole document is the dictionary: a word broken on one page is usually whole elsewhere
        vocabulary = document_vocabulary(texts) if self.dehyphenate else frozenset()
        joined_total = 0

        for page, text in zip(doc.pages, texts, strict=True):
            if self.dehyphenate:
                text, joined = join_broken_words(text, vocabulary)
                joined_total += joined
            if not text:
                continue
            for piece in self._splitter.split_text(text):
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=stable_id(doc.doc_id, str(index)),
                        doc_id=doc.doc_id,
                        text=piece,
                        page_number=page.page_number,
                        index=index,
                        metadata={"source": source, "method": page.method},
                    )
                )

        ms = (time.perf_counter() - start) * 1000
        log.info(
            "Chunked %s: %d pages -> %d chunks in %.1f ms "
            "(%d broken words joined, %d header/footer lines removed)",
            source,
            doc.page_count,
            len(chunks),
            ms,
            joined_total,
            removed_total,
        )
        return tuple(chunks)


def _demo() -> None:
    """Show a chunk, then compare chunk sizes: count, average length, overlap cost."""
    from litrarag.config import settings
    from litrarag.logging_setup import setup_logging
    from litrarag.schemas import Page

    setup_logging("INFO")

    paragraphs = [
        " ".join(f"Sentence {p}.{s} explains how LitraRag handles part {s}." for s in range(6))
        for p in range(150)
    ]
    pages = tuple(
        Page(n + 1, "\n\n".join(paragraphs[n * 10 : (n + 1) * 10]), "text") for n in range(15)
    )
    doc = Document(stable_id("chunker demo"), "demo.txt", "txt", pages, {"file_name": "demo.txt"})
    total_chars = sum(len(normalize_text(p.text)) for p in pages)

    default = LangChainChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    first = default.split(doc)[0]
    log.info("First chunk (page %d, %d chars):\n%s", first.page_number, len(first.text), first.text)

    log.info("%5s | %7s | %6s | %9s | %s", "size", "overlap", "chunks", "avg chars", "extra stored")
    for size in (300, 500, 800, 1200):
        overlap = size // 8
        chunks = LangChainChunker(chunk_size=size, chunk_overlap=overlap).split(doc)
        stored = sum(len(c.text) for c in chunks)
        log.info(
            "%5d | %7d | %6d | %9.0f | %+.0f%%",
            size,
            overlap,
            len(chunks),
            stored / len(chunks),
            (stored / total_chars - 1) * 100,
        )

    broken = "This phenom-\nenon is a phenomenon; knee-\ndominant work."
    fixed, joined = join_broken_words(broken, document_vocabulary([broken]))
    log.info("De-hyphenation: %r -> %r (%d joined)", broken, fixed, joined)


if __name__ == "__main__":
    _demo()
