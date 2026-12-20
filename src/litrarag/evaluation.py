"""Evaluation set: load golden questions and decide whether text contains the evidence.

Shared by scripts/check_golden.py and scripts/run_eval.py, so "a match" is
defined in exactly one place.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

QUESTION_TYPES = frozenset(
    {"keyword", "paraphrase", "numeric", "multi_source", "ocr", "unanswerable"}
)

# Characters that PDF extraction and OCR produce in different forms
_SAME_CHAR = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-",  # dashes
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',  # curly quotes
        "\u00a0": " ",  # non-breaking space
    }
)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Make text comparable: unify unicode forms, dashes, quotes, spaces and case. Pure."""
    text = unicodedata.normalize("NFKC", text).translate(_SAME_CHAR)
    return _SPACES.sub(" ", text).strip().casefold()


@dataclass(frozen=True)
class Evidence:
    source: str  # file name only, e.g. "Training Splits.pdf"
    page: int
    text: str


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    question: str
    type: str
    evidence: tuple[Evidence, ...]
    answer: str

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


def contains_evidence(evidence: Evidence, source_name: str, chunk_text: str) -> bool:
    """True if this chunk comes from the evidence's file and contains its phrase. Pure."""
    return source_name == evidence.source and normalize(evidence.text) in normalize(chunk_text)


def load_golden(path: Path | str) -> list[GoldenQuestion]:
    """Read a JSONL golden file. Collects ALL problems and reports them together."""
    questions: list[GoldenQuestion] = []
    errors: list[str] = []
    seen: set[str] = set()

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            q = GoldenQuestion(
                id=raw["id"],
                question=raw["question"],
                type=raw["type"],
                evidence=tuple(
                    Evidence(e["source"], int(e["page"]), e["text"]) for e in raw["evidence"]
                ),
                answer=raw["answer"],
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"line {lineno}: {exc!r}")
            continue

        if q.id in seen:
            errors.append(f"line {lineno}: duplicate id {q.id!r}")
        if q.type not in QUESTION_TYPES:
            errors.append(f"line {lineno}: {q.id}: unknown type {q.type!r}")
        if (q.type == "unanswerable") == q.answerable:
            errors.append(
                f"line {lineno}: {q.id}: 'unanswerable' needs empty evidence; other types need some"
            )
        seen.add(q.id)
        questions.append(q)

    if errors:
        raise ValueError("Invalid golden file:\n  " + "\n  ".join(errors))
    return questions
