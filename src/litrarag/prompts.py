"""Prompt templates for answering questions from retrieved chunks.

Prompts are versioned like code: improve one by adding a new version,
keep the old one to compare, and point DEFAULT_PROMPT at the best.
"""

from collections.abc import Sequence

from langchain_core.prompts import ChatPromptTemplate

from litrarag.schemas import SearchHit

# V1: rules and context in the system message. Grounded, but cites loosely.
RAG_PROMPT_V1 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using ONLY the numbered context passages below.\n"
            "Cite the passages you use, like [1] or [2].\n"
            "If the context does not contain the answer, say that you could not find it "
            "in the documents. Do not guess.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

# V2: context next to the question in the user message; small models attend to it better.
RAG_PROMPT_V2 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about the user's documents, using only the context "
            "they provide. Do not use outside knowledge. Keep answers short and direct. "
            "Cite the passages you use inline, for example: 'Squats work the quads [1].' "
            "If the context does not contain the answer, say: "
            "'I could not find this in your documents.'",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

# V3: answering is the default; refusing is the exception. Ends with "Answer:".
RAG_PROMPT_V3 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using the context passages. Do not use outside knowledge. "
            "Keep the answer short. You may cite passages like [1]. "
            "Only if none of the passages answers the question, say: "
            "'I could not find this in your documents.'",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}\nAnswer:"),
    ]
)

# V4: no quote marks in the example; own words; passages are in the authors' voice.
RAG_PROMPT_V4 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about the user's documents, using only the context "
            "passages they provide. Do not use outside knowledge. "
            "The passages were written by the documents' authors, not by you: when a "
            "passage says 'I' or 'me', it means the author, so refer to them as 'the author'. "
            "Answer in your own words, in one to three short sentences or a short list. "
            "After each fact, put the number of the passage it came from in square brackets, "
            "like [1]. If no passage answers the question, say: "
            "I could not find this in your documents.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

# V5: V4's own words, plus two guards from experiment 5a:
# keep numbers exact with what they count (q14), refuse when passages are only related (q18).
RAG_PROMPT_V5 = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about the user's documents, using only the context "
            "passages they provide. Do not use outside knowledge. "
            "The passages were written by the documents' authors, not by you: when a "
            "passage says 'I' or 'me', it means the author, so refer to them as 'the author'. "
            "Answer in your own words, in one to three short sentences or a short list. "
            "Keep every number exactly as written, together with its unit and what it counts. "
            "After each fact, put the number of the passage it came from in square brackets, "
            "like [1]. "
            "If no passage directly answers the question, even if some passages are about "
            "a related topic, say only: I could not find this in your documents.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

DEFAULT_PROMPT = RAG_PROMPT_V2

# Every prompt version by name, so config can choose one: RAG_PROMPT=v4
PROMPTS: dict[str, ChatPromptTemplate] = {
    "v1": RAG_PROMPT_V1,
    "v2": RAG_PROMPT_V2,
    "v3": RAG_PROMPT_V3,
    "v4": RAG_PROMPT_V4,
    "v5": RAG_PROMPT_V5,
}

NO_CONTEXT_REPLY = "I couldn't find anything about that in your documents."


def format_context(hits: Sequence[SearchHit]) -> str:
    """Number each passage and label it with its source file and page. Pure."""
    blocks = []
    for n, hit in enumerate(hits, start=1):
        source = hit.chunk.metadata.get("source", "unknown")
        blocks.append(f"[{n}] ({source}, page {hit.chunk.page_number})\n{hit.chunk.text}")
    return "\n\n".join(blocks)


def format_context_plain(hits: Sequence[SearchHit]) -> str:
    """Number each passage, without file and page labels. Pure."""
    return "\n\n".join(f"[{n}] {hit.chunk.text}" for n, hit in enumerate(hits, start=1))
