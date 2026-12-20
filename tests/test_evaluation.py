import json

import pytest

from litrarag.evaluation import (
    Evidence,
    GoldenQuestion,
    contains_evidence,
    first_hit_rank,
    load_golden,
    normalize,
    score,
)


def test_normalize_unifies_dashes_quotes_spaces_and_case():
    assert normalize("Week A \u2013 Day\n1\u2019s  PLAN") == "week a - day 1's plan"


def test_normalize_splits_ligatures():
    assert normalize("\ufb01sh") == "fish"  # the "ﬁ" ligature from the Eatwell poster


def test_contains_evidence_needs_same_file_and_phrase():
    ev = Evidence("a.pdf", 1, "Ten  sets")
    assert contains_evidence(ev, "a.pdf", "Do ten sets per week")
    assert not contains_evidence(ev, "b.pdf", "Do ten sets per week")
    assert not contains_evidence(ev, "a.pdf", "Do five sets per week")


def _write(tmp_path, *rows):
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def _row(qid="q1", qtype="keyword", evidence=None):
    if evidence is None:
        evidence = [{"source": "a.pdf", "page": 1, "text": "x"}]
    return {"id": qid, "question": "?", "type": qtype, "evidence": evidence, "answer": "!"}


def test_load_golden_reads_valid_file(tmp_path):
    questions = load_golden(_write(tmp_path, _row(), _row("q2", "unanswerable", [])))
    assert [q.id for q in questions] == ["q1", "q2"]
    assert questions[0].answerable and not questions[1].answerable


def test_load_golden_reports_all_problems_together(tmp_path):
    path = _write(tmp_path, _row(), _row(), _row("q3", "nonsense"), _row("q4", "unanswerable"))
    with pytest.raises(ValueError) as err:
        load_golden(path)
    message = str(err.value)
    assert "duplicate id 'q1'" in message
    assert "unknown type 'nonsense'" in message
    assert "q4" in message  # unanswerable with evidence


def _question(*evidence):
    return GoldenQuestion("q", "?", "multi_source", tuple(evidence), "!")


def test_first_hit_rank_finds_the_first_matching_chunk():
    q = _question(Evidence("a.pdf", 1, "ten sets"))
    retrieved = [("a.pdf", "nothing here"), ("b.pdf", "ten sets"), ("a.pdf", "do Ten  Sets")]
    assert first_hit_rank(q, retrieved) == 3  # rank 2 is the wrong file


def test_first_hit_rank_accepts_any_evidence():
    q = _question(Evidence("a.pdf", 1, "alpha"), Evidence("b.pdf", 1, "beta"))
    assert first_hit_rank(q, [("x.pdf", "zzz"), ("b.pdf", "beta!")]) == 2


def test_first_hit_rank_miss_is_none():
    q = _question(Evidence("a.pdf", 1, "alpha"))
    assert first_hit_rank(q, [("a.pdf", "beta")]) is None


def test_score_computes_hit_at_k_and_mrr():
    s = score([1, 3, None, 2])
    assert s.questions == 4
    assert s.hit_at == {1: 0.25, 3: 0.75, 5: 0.75}
    assert s.mrr == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)
