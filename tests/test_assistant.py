"""Comprehensive tests for parsing, retrieval, grounding, edge cases, and unseen handbooks."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from assistant import answer
from assistant.answerer import REFUSAL_ANSWER
from assistant.parser import parse_handbook
from assistant.qa import handbook_path, load_handbook
from assistant.retriever import BM25Retriever, HybridRetriever, LSARetriever, VectorRetriever
from data.generate import handbook as build_handbook
from data.generate import inr, values

EVAL_PATH = Path(__file__).resolve().parent / "eval_set.json"
EVAL_ITEMS = json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def simple(text: str) -> str:
    """Normalize currency symbols, Indian/Western commas, case, and whitespace."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


@pytest.mark.parametrize("item", EVAL_ITEMS, ids=lambda x: x["id"])
def test_comprehensive_eval_set(item: dict) -> None:
    got = answer(item["question"])
    assert set(got) == {"answer", "section"}
    assert isinstance(got["answer"], str)
    assert len(got["answer"]) < 800, f"Answer exceeded 800 chars: {len(got['answer'])}"

    if item["section"] is None:
        assert got["section"] is None
        assert got["answer"] == REFUSAL_ANSWER
        return

    match = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
    assert match and match.group(1) == item["section"], (
        f"Expected section {item['section']}, got {got['section']!r} with answer {got['answer']!r}"
    )
    norm_ans = simple(got["answer"])
    for fact in item["must_include"]:
        assert re.search(rf"\b{re.escape(fact)}\b", norm_ans), (
            f"Missing {fact!r} in {got['answer']!r}"
        )
    for forbidden in item["must_exclude"]:
        assert not re.search(rf"\b{re.escape(forbidden)}\b", norm_ans), (
            f"Forbidden {forbidden!r} appeared in {got['answer']!r}"
        )


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   \t\n  ",
        "???!...",
        "\x00\x01\x02",
        "a" * 2500,
        None,
        12345,
    ],
)
def test_empty_and_malformed_inputs(bad_input) -> None:
    got = answer(bad_input)
    assert got == {"answer": REFUSAL_ANSWER, "section": None}


def test_missing_and_malformed_handbook_graceful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "does_not_exist.md"
    monkeypatch.setenv("HANDBOOK_PATH", str(missing))
    assert handbook_path() == missing
    with pytest.raises(FileNotFoundError):
        load_handbook()
    assert answer("How many casual leaves do I get?") == {"answer": REFUSAL_ANSWER, "section": None}

    malformed = tmp_path / "malformed.md"
    malformed.write_text("Random unformatted text without any chapters or sections.\n", encoding="utf-8")
    monkeypatch.setenv("HANDBOOK_PATH", str(malformed))
    assert answer("How many casual leaves do I get?") == {"answer": REFUSAL_ANSWER, "section": None}


def test_unseen_handbook_invariance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero hardcoded policy numbers by testing against a freshly generated unseen handbook."""
    v = values("unseen.verifier@tarangini.example.com", salt="hidden-eval-salt-2026")
    unseen_path = tmp_path / "unseen_handbook.md"
    unseen_path.write_text(build_handbook(v), encoding="utf-8")
    monkeypatch.setenv("HANDBOOK_PATH", str(unseen_path))

    # 4.1 Casual leave
    r_cl = answer("How many casual leaves do I get in a year?")
    assert "4.1" in str(r_cl["section"])
    assert re.search(rf"\b{v['casual']}\b", simple(r_cl["answer"]))

    # 5.1 Hybrid work (must reflect unseen anchor day and wfh_days, not old_wfh)
    r_wfh = answer("How many days a week can I work from home?")
    assert "5.1" in str(r_wfh["section"])
    assert re.search(rf"\b{v['wfh_days']}\b", simple(r_wfh["answer"]))
    assert v["anchor"].lower() in simple(r_wfh["answer"])

    # 6.2 Table + city uplift
    r_hotel = answer("What is the hotel limit per night for grade G2 in India?")
    assert "6.2" in str(r_hotel["section"])
    assert str(v["hotel_g2"]) in simple(r_hotel["answer"])

    # 11.2 Parents cover (Indian comma format)
    r_parents = answer("What is the sum insured for my parents?")
    assert "11.2" in str(r_parents["section"])
    assert str(v["parent_cover"]) in simple(r_parents["answer"])
    assert inr(v["parent_cover"]) in r_parents["answer"]

    # Appendix A conflict must resolve to active 8.1
    r_notice = answer("Under the 2020 policy, what is the notice period for a confirmed G2 employee?")
    assert "8.1" in str(r_notice["section"])
    assert re.search(rf"\b{v['notice_conf']}\b", simple(r_notice["answer"]))
    assert not re.search(rf"\b{v['old_notice']}\b", simple(r_notice["answer"]))


def test_parser_and_retrievers_direct() -> None:
    parsed = parse_handbook(load_handbook())
    assert len(parsed.active_sections) >= 95
    assert len(parsed.superseded_sections) == 4
    assert all(s.section_id.startswith("A.") for s in parsed.superseded_sections)
    assert parsed.abbreviations.get("wfh") == "work from home"
    assert parsed.abbreviations.get("f&f") == "full and final settlement"

    bm25 = BM25Retriever(parsed.active_sections, abbreviations=parsed.abbreviations)
    vec = VectorRetriever(parsed.active_sections, abbreviations=parsed.abbreviations)
    lsa = LSARetriever(parsed.active_sections, abbreviations=parsed.abbreviations)
    hybrid = HybridRetriever(parsed)

    q = "What is the hotel limit per night for grade G2?"
    assert bm25.search(q, top_k=1)[0].section.section_id == "6.2"
    assert vec.search(q, top_k=1)[0].section.section_id == "6.2"
    assert len(lsa.search(q, top_k=3)) >= 1
    assert hybrid.search(q, top_k=1)[0].section.section_id == "6.2"
