"""Tests for prompts.py and generator.py. LangChain's fake chat model replaces Ollama."""

from typing import get_args

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from litrarag.config import PromptVersion
from litrarag.generator import LangChainGenerator
from litrarag.prompts import NO_CONTEXT_REPLY, PROMPTS, RAG_PROMPT_V1, RAG_PROMPT_V2, format_context
from litrarag.schemas import Chunk, SearchHit
from tests.helpers import needs_ollama_llm


def make_hit(text: str, source: str = "book.pdf", page: int = 3) -> SearchHit:
    return SearchHit(
        Chunk(f"{source}-{page}", "doc", text, page, 0, {"source": source}), 1.0, "hybrid"
    )


def fake_generator(*replies: str) -> tuple[LangChainGenerator, FakeListChatModel]:
    llm = FakeListChatModel(responses=list(replies))
    return LangChainGenerator("fake-model", llm=llm), llm


# --- Prompts: pure, no LLM ------------------------------------------------------


def test_format_context_numbers_and_labels_passages():
    context = format_context([make_hit("First text.", page=3), make_hit("Second text.", page=7)])
    assert "[1] (book.pdf, page 3)\nFirst text." in context
    assert "[2] (book.pdf, page 7)\nSecond text." in context


def test_prompt_contains_rules_context_and_question():
    messages = RAG_PROMPT_V1.format_messages(context="[1] some passage", question="What is it?")
    assert "Do not guess" in messages[0].content
    assert "[1] some passage" in messages[0].content
    assert messages[1].content == "What is it?"


def test_v2_puts_context_next_to_the_question():
    messages = RAG_PROMPT_V2.format_messages(context="[1] some passage", question="What is it?")
    assert "outside knowledge" in messages[0].content
    assert "[1] some passage" in messages[1].content
    assert "What is it?" in messages[1].content


def test_curly_braces_in_chunk_text_are_safe():
    context = format_context([make_hit("Use {placeholder} syntax.")])
    for prompt in (RAG_PROMPT_V1, RAG_PROMPT_V2):
        messages = prompt.format_messages(context=context, question="q")
        assert any("{placeholder}" in message.content for message in messages)


# --- Generator ----------------------------------------------------------------------


def test_answer_returns_text_sources_and_model():
    generator, _ = fake_generator("Squats work the quads [1].")
    hits = [make_hit("Squats train the quadriceps.")]

    answer = generator.answer("What do squats work?", hits)

    assert answer.text == "Squats work the quads [1]."
    assert answer.hits == tuple(hits)
    assert answer.model == "fake-model"
    assert answer.latency_ms >= 0


def test_stream_yields_the_whole_answer_in_pieces():
    generator, _ = fake_generator("Hip thrusts.")
    pieces = list(generator.stream("q", [make_hit("text")]))
    assert len(pieces) > 1  # streamed, not one block
    assert "".join(pieces) == "Hip thrusts."


def test_no_hits_skips_the_llm():
    generator, llm = fake_generator("this reply must not be used")
    answer = generator.answer("Anything about rockets?", [])
    assert answer.text == NO_CONTEXT_REPLY
    assert llm.i == 0  # the fake model was never called


# --- Real Ollama ----------------------------------------------------------------------


@pytest.mark.integration
@needs_ollama_llm
@pytest.mark.xfail(
    reason="llama3.2:1b refuses with a single short passage under every prompt tried "
    "(see docs/decisions.md); expected to pass with a larger model",
    strict=False,
)
def test_real_llama_answers_when_the_context_has_it():
    generator = LangChainGenerator("llama3.2:1b")
    hits = [make_hit("Error code E-4417 on the panel means the backup battery needs replacing.")]
    answer = generator.answer("What does error code E-4417 mean?", hits)
    assert "battery" in answer.text.lower()


@pytest.mark.integration
@needs_ollama_llm
def test_real_llama_declines_when_the_context_lacks_it():
    generator = LangChainGenerator("llama3.2:1b")
    hits = [make_hit("Squats train the quadriceps and glutes.")]
    answer = generator.answer("What is the capital of France?", hits)
    assert "could not find" in answer.text.lower()


def test_every_prompt_version_has_a_template():
    assert set(PROMPTS) == set(get_args(PromptVersion))
