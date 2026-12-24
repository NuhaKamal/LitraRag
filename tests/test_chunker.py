"""Tests for chunker.py. No external services: plain Python and LangChain."""

from litrarag.chunker import (
    LangChainChunker,
    document_vocabulary,
    find_page_furniture,
    join_broken_words,
    normalize_text,
    strip_page_furniture,
)
from litrarag.schemas import Document, ExtractionMethod, Page


def make_doc(*page_texts: str, method: ExtractionMethod = "text") -> Document:
    pages = tuple(Page(n + 1, text, method) for n, text in enumerate(page_texts))
    return Document("doc1", "notes.pdf", "pdf", pages, {"file_name": "notes.pdf"})


def numbered_words(count: int) -> str:
    return " ".join(f"w{i}" for i in range(count))


# --- normalize_text: pure ----------------------------------------------------


def test_normalize_collapses_spaces_and_blank_lines():
    assert normalize_text("a   b\t c\n\n\n\nd  \n e") == "a b c\n\nd\ne"


def test_normalize_keeps_paragraph_breaks():
    assert normalize_text("para one\n\npara two") == "para one\n\npara two"


def test_normalize_handles_windows_line_endings():
    assert normalize_text("line one\r\nline two") == "line one\nline two"


# --- Splitting ----------------------------------------------------------------


def test_short_page_becomes_one_chunk():
    chunks = LangChainChunker(chunk_size=200, chunk_overlap=20).split(make_doc("Short page."))
    assert len(chunks) == 1
    assert chunks[0].text == "Short page."


def test_long_page_is_split_within_size():
    chunks = LangChainChunker(chunk_size=100, chunk_overlap=10).split(make_doc(numbered_words(500)))
    assert len(chunks) > 1
    assert all(len(c.text) <= 100 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = LangChainChunker(chunk_size=100, chunk_overlap=20).split(make_doc(numbered_words(300)))
    last_word_of_first = chunks[0].text.split()[-1]
    assert last_word_of_first in chunks[1].text.split()


def test_empty_pages_are_skipped():
    chunks = LangChainChunker().split(make_doc("Page one text.", "   \n\n  ", "Page three text."))
    assert [c.page_number for c in chunks] == [1, 3]


# --- Chunk fields ---------------------------------------------------------------


def test_chunks_record_their_page_number():
    doc = make_doc("First page.", numbered_words(300))
    chunks = LangChainChunker(chunk_size=100, chunk_overlap=10).split(doc)
    assert chunks[0].page_number == 1
    assert all(c.page_number == 2 for c in chunks[1:])


def test_index_is_continuous_across_pages():
    doc = make_doc(numbered_words(200), numbered_words(200))
    chunks = LangChainChunker(chunk_size=100, chunk_overlap=10).split(doc)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_ids_are_deterministic_and_unique():
    doc = make_doc(numbered_words(400))
    chunker = LangChainChunker(chunk_size=100, chunk_overlap=10)
    first, second = chunker.split(doc), chunker.split(doc)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)


def test_metadata_records_source_and_method():
    chunks = LangChainChunker().split(make_doc("Scanned text here.", method="ocr"))
    assert chunks[0].metadata["source"] == "notes.pdf"
    assert chunks[0].metadata["method"] == "ocr"


def test_broken_word_is_joined_when_whole_word_exists():
    vocab = document_vocabulary(["the phenomenon is real"])
    assert join_broken_words("This phenom-\nenon has led", vocab) == ("This phenomenon has led", 1)


def test_compound_keeps_hyphen_and_loses_line_break():
    vocab = document_vocabulary(["knee-dominant movements"])
    assert join_broken_words("knee-\ndominant work", vocab) == ("knee-dominant work", 0)


def test_unknown_word_keeps_hyphen():
    assert join_broken_words("pear-\nshaped", frozenset()) == ("pear-shaped", 0)


def test_capitalised_start_is_joined():
    vocab = document_vocabulary(["cardiovascular health"])
    assert join_broken_words("Cardio-\nvascular", vocab) == ("Cardiovascular", 1)


def test_hyphen_before_a_capital_is_not_touched():
    assert join_broken_words("list-\nThe end", frozenset({"listthe"})) == ("list-\nThe end", 0)


def test_hyphen_within_a_line_is_not_touched():
    assert join_broken_words("multi-joint", frozenset({"multijoint"})) == ("multi-joint", 0)


def _page(i: int, top: str = "Running Header", bottom: str = "Copyright 2010") -> str:
    body = "\n".join(f"Page {i} line {j} about topic {i * 31 + j}." for j in range(12))
    return f"{top}\n{100 + i}\n{body}\n{bottom}"


def test_repeated_edge_lines_are_found():
    headers, _ = find_page_furniture([_page(i) for i in range(6)])
    assert {"Running Header", "Copyright 2010"} <= headers


def test_furniture_and_page_numbers_are_removed():
    pages = [_page(i) for i in range(6)]
    headers, watermarks = find_page_furniture(pages)
    text, removed = strip_page_furniture(pages[0], headers, watermarks)
    assert "Running Header" not in text and "Copyright 2010" not in text
    assert "\n100\n" not in f"\n{text}\n"
    assert removed == 3


def test_header_words_in_the_middle_are_kept():
    page = _page(0).replace("Page 0 line 5", "Running Header")
    text, _ = strip_page_furniture(page, frozenset({"Running Header"}), frozenset())
    assert "Running Header about topic" in text  # the mid-page line stays


def test_short_pages_are_never_stripped():
    slide = "SQUAT\nBENCH PRESS\n4x5\n12"
    assert strip_page_furniture(slide, frozenset({"SQUAT"}), frozenset()) == (slide, 0)


def test_watermark_is_removed_anywhere():
    pages = [_page(i).replace(f"Page {i} line 6", "SAMPLE\nPage") for i in range(10)]
    _, watermarks = find_page_furniture(pages)
    assert "SAMPLE" in watermarks


def test_stray_symbols_are_never_headers():
    pages = [_page(i, top="m", bottom="=") for i in range(6)]
    headers, _ = find_page_furniture(pages)
    assert "m" not in headers and "=" not in headers
