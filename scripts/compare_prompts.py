"""Compare prompt versions on the two behaviors we need: answering and declining.

Run with:  uv run python scripts/compare_prompts.py   (Ollama running)
"""

from litrarag.config import settings
from litrarag.generator import LangChainGenerator
from litrarag.prompts import RAG_PROMPT_V2, RAG_PROMPT_V4, format_context
from litrarag.schemas import Chunk, SearchHit


def hit(text: str) -> SearchHit:
    return SearchHit(Chunk("c1", "doc", text, 3, 0, {"source": "manual.pdf"}), 1.0, "hybrid")


CASES = [
    # (behavior, question, the only passage, acceptable answers: any one counts as a pass)
    (
        "answer",
        "What does error code E-4417 mean?",
        "Error code E-4417 on the panel means the backup battery needs replacing.",
        ("battery",),
    ),
    (
        "decline",
        "What is the capital of France?",
        "Squats train the quadriceps and glutes.",
        ("could not find",),
    ),
    (
        "voice",
        "Can you make a workout plan for me?",
        "If you'd like me to create custom workout and nutrition programs for you, "
        "just send me an email and I'll get you all the details.",
        ("author", "could not find"),  # must not offer coaching in its own name
    ),
]
RUNS = 3

VARIANTS = [
    ("V2 + labels", RAG_PROMPT_V2, format_context),
    ("V4 + labels", RAG_PROMPT_V4, format_context),
]

for name, prompt, formatter in VARIANTS:
    generator = LangChainGenerator(
        settings.llm_model,
        base_url=settings.llm_url,
        keep_alive=settings.limits.ollama_keep_alive,
        prompt=prompt,
        context_formatter=formatter,
    )
    for behavior, question, passage, expected in CASES:
        passed = 0
        text = ""
        for _ in range(RUNS):
            text = generator.answer(question, [hit(passage)]).text
            passed += any(e in text.lower() for e in expected)
        print(f"{name}  {behavior:<8} {passed}/{RUNS}   last answer: {text[:60]!r}")
