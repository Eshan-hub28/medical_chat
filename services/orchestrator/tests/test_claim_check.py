"""Unit tests for deterministic claim verification (D-082)."""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from orchestrator import claim_check
from orchestrator.honesty_flags import (
    REMOVED_UNCITED_DOSE_TEXT,
    REMOVED_UNCITED_STATEMENT_TEXT,
    REMOVED_UNSUPPORTED_CLAIM_TEXT,
    SentenceStreamGate,
    classify_statement_piece,
    gate_answer_text,
)
from orchestrator.models import CitationMetadata


def _chunk(chunk_id: str, text: str) -> CitationMetadata:
    return CitationMetadata(
        chunk_id=chunk_id,
        source_id=f"src-{chunk_id}",
        source_org="openFDA",
        title="Product Label",
        year=2025,
        evidence_tier=1,
        source_url="https://example.org/label",
        parent_section="Dosing",
        text=text,
        score=0.9,
    )


def _stream_chars(text: str, chunks: list[CitationMetadata]) -> tuple[str, list[Any]]:
    gate = SentenceStreamGate(chunks, statement_gate=True)
    parts: list[str] = []
    for ch in text:
        out = gate.feed(ch)
        if out:
            parts.append(out)
    tail = gate.flush()
    if tail:
        parts.append(tail)
    return "".join(parts), gate.flags


def test_2a_unicode_nfkc_format_chars_and_curly_apostrophe() -> None:
    # NFKC vulgar fraction + fraction slash + format char Cf + m^2 / m²
    assert claim_check.extract_number_values("Take ½ tablet daily") == {"0.5"}
    assert claim_check.extract_number_values("Give 5\u200b00 mg") == {"500"}
    assert claim_check.extract_number_values("eGFR < 30 mL/min/1.73 m²") == {
        "30",
        "1.73",
        "2",
    }
    assert claim_check.extract_number_values("eGFR < 30 mL/min/1.73 m^2") == {
        "30",
        "1.73",
        "2",
    }
    assert claim_check.has_patient_directed_wording("For this patient\u2019s kidney function")


def test_2b_non_quantity_phrases_excluded() -> None:
    phrases = [
        "Elimination half-life is prolonged",
        "Elimination half life is prolonged",
        "Double-blind trial design",
        "Double blind study",
        "Single-blind assessment",
        "Metformin is one of the options",
        "Use one or more agents",
        "Check at least one of the criteria",
        "Single-centre cohort",
        "Single-center cohort",
        "First-line, second-line, or third-line therapy",
    ]
    for phrase in phrases:
        assert claim_check.extract_number_values(phrase) == set(), phrase


def test_2c_frequency_equivalents_canonical_without_leaking_digits() -> None:
    freq_1d = [
        "once daily",
        "once a day",
        "OD",
        "QD",
        "every 24 hours",
        "q24h",
    ]
    freq_2d = [
        "twice daily",
        "twice a day",
        "BD",
        "BID",
        "every 12 hours",
        "q12h",
    ]
    freq_3d = ["three times daily", "thrice daily", "TDS", "TID", "every 8 hours", "q8h"]
    freq_4d = ["four times daily", "QID", "QDS", "every 6 hours", "q6h"]

    for item in freq_1d:
        assert claim_check.extract_number_values(f"Give 500 mg {item}") == {"500", "FREQ_1D"}
    for item in freq_2d:
        assert claim_check.extract_number_values(f"Give 500 mg {item}") == {"500", "FREQ_2D"}
    for item in freq_3d:
        assert claim_check.extract_number_values(f"Give 500 mg {item}") == {"500", "FREQ_3D"}
    for item in freq_4d:
        assert claim_check.extract_number_values(f"Give 500 mg {item}") == {"500", "FREQ_4D"}

    # Ensure digits inside FREQ_2D (like "2") or "every 12 hours" do NOT leak into digit set
    assert claim_check.extract_number_values("twice daily") == {"FREQ_2D"}
    assert claim_check.extract_number_values("every 12 hours") == {"FREQ_2D"}

    # Equivalence in gate, mismatch withheld
    c_12h = _chunk("c1", "Administer 500 mg every 12 hours.")
    c_24h = _chunk("c2", "Administer 500 mg every 24 hours.")
    kept_out, kept_flags = gate_answer_text(
        "Administer 500 mg twice daily [c1].", [c_12h], statement_gate=True
    )
    assert kept_out == "Administer 500 mg twice daily [c1]."
    assert kept_flags == []

    bad_out, bad_flags = gate_answer_text(
        "Anchor [c2].\nAdminister 500 mg twice daily [c2].", [c_24h], statement_gate=True
    )
    assert REMOVED_UNSUPPORTED_CLAIM_TEXT in bad_out
    assert any(f.flag_type == "claim_unsupported_removed" for f in bad_flags)


def test_2d_numeric_normalizations() -> None:
    assert claim_check.extract_number_values("1,000 mg") == {"1000"}
    assert claim_check.extract_number_values("1,00,000 units") == {"100000"}
    assert claim_check.extract_number_values("1\u2009000 mg") == {"1000"}
    assert claim_check.extract_number_values("1\u00a0500 mg") == {"1500"}
    assert claim_check.extract_number_values("1 500 mg") == {"1", "500"}
    assert claim_check.extract_number_values("1 500 mg", sentence_side=True) == {
        "1",
        "500",
        "1500",
    }
    assert claim_check.extract_number_values("2,500.50 mg") == {"2500.5"}
    assert claim_check.extract_number_values(".5 mg vs 0.50 mg vs 2.0 g") == {"0.5", "2"}
    assert claim_check.extract_number_values("½ tablet and 1/2 tablet") == {"0.5"}
    assert claim_check.extract_number_values("1½ tablets") == {"1.5"}
    assert claim_check.extract_number_values("¼ or 3/4") == {"0.25", "0.75"}
    assert claim_check.extract_number_values("Vildagliptin/metformin 50/500 mg") == {"50", "500"}
    assert claim_check.extract_number_values("Range 5-10 mg, 5\u201310 mg, or 5 to 10 mg") == {
        "5",
        "10",
    }
    assert (
        claim_check.claim_check_piece("Use 1 500 mg [c1].", {"c1": _chunk("c1", "Take 2 500 mg.")})
        == "number_missing"
    )


def test_d085_markdown_entities_space_grouping_unparsed_patient_and_crash_safety(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Markdown & HTML entities stripped before extraction
    c_empty = _chunk("c1", "Monitor clinically without dosing numbers.")
    for split_num in ("Give **2**5 mg [c1].", "Give 2`5` mg [c1]."):
        out, flags = gate_answer_text(f"Anchor [c1].\n{split_num}", [c_empty], statement_gate=True)
        assert out == f"Anchor [c1].\n{REMOVED_UNSUPPORTED_CLAIM_TEXT}"
        assert [f.flag_type for f in flags] == ["claim_unsupported_removed"]

    # 2. Space grouping ONLY across U+2009 / U+202F / U+00A0, never ordinary space
    c_two_500 = _chunk("c1", "Take 2 500 mg tablets.")
    assert claim_check.claim_check_piece("Give 2500 mg [c1].", {"c1": c_two_500}) is not None
    assert claim_check.extract_number_values("2\u2009000 mg") == {"2000"}
    assert claim_check.extract_number_values("2&nbsp;000 mg") == {"2000"}
    assert claim_check.extract_number_values("2 500 mg") == {"2", "500"}
    assert claim_check.extract_number_values("2 500 mg", sentence_side=True) == {
        "2",
        "500",
        "2500",
    }
    assert (
        claim_check.claim_check_piece(
            "Give 2 500 mg [c1].", {"c1": _chunk("c1", "Take 2 tablets of 500 mg.")}
        )
        == "number_missing"
    )

    # 4. Unparsed Unicode numeric glyphs always add UNPARSED on sentence side only
    for glyph in ("五十", "፭"):
        assert (
            claim_check.claim_check_piece(
                f"Give {glyph} mg [c1].",
                {"c1": _chunk("c1", f"Give {glyph} mg.")},
            )
            == "number_missing"
        )

    # 5. Patient phrases: whitespace collapse + markdown strip + exception phrases
    c_40 = _chunk("c1", "Enrolled 40 patients in the study.")
    assert claim_check.claim_check_piece("Monitor this  patient [c1].", {"c1": c_40}) == (
        "patient_wording"
    )
    assert claim_check.claim_check_piece("Monitor this **patient** [c1].", {"c1": c_40}) == (
        "patient_wording"
    )
    kept_series, flags_series = gate_answer_text(
        "In this case series of 40 patients [c1].", [c_40], statement_gate=True
    )
    assert kept_series == "In this case series of 40 patients [c1]."
    assert flags_series == []

    # 7. Frequency additions
    for text, expected in (
        ("Give 500 mg 24-hourly", {"500", "FREQ_1D"}),
        ("Give 500 mg 12-hourly", {"500", "FREQ_2D"}),
        ("Give 500 mg 12 hourly", {"500", "FREQ_2D"}),
        ("Give 500 mg 8-hourly", {"500", "FREQ_3D"}),
        ("Give 500 mg 6-hourly", {"500", "FREQ_4D"}),
    ):
        assert claim_check.extract_number_values(text) == expected

    # 6. Crash safety: monkeypatched extractor failure fails closed with check_error, no 500
    from orchestrator.models import OrchestratorRequest
    from orchestrator.pipeline import ClinicalOrchestrator
    from orchestrator.retriever import HybridRetriever

    class _SimpleBedrock:
        def converse(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "output": {
                    "message": {
                        "content": [{"text": "Anchor [c1].\nGive 500 mg [c1]."}]
                    }
                }
            }

        def converse_stream(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "stream": [
                    {"contentBlockDelta": {"delta": {"text": "Anchor [c1].\nGive 500 mg [c1]."}}}
                ]
            }

    c_500 = _chunk("c1", "Give 500 mg twice daily.")
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=lambda _q, _k: ([c_500], "idx-err")),
        bedrock_client=_SimpleBedrock(),
        enable_diagnosis_cds=False,
    )

    def _boom(*_args: Any, **_kwargs: Any) -> set[str]:
        raise RuntimeError("SECRET_CRASH_DETAIL")

    with caplog.at_level(logging.WARNING, logger="orchestrator.claim_check"):
        monkeypatch.setattr(claim_check, "_extract_number_values_impl", _boom)
        caplog.clear()
        res_json = orch.run(OrchestratorRequest(query="Metformin dose?", stream=False))
        stream_events = list(orch.stream_chat(OrchestratorRequest(query="Metformin dose?")))
        res_stream = "".join(e["data"]["text"] for e in stream_events if e["event"] == "token")

    assert res_json.answer == res_stream
    assert REMOVED_UNSUPPORTED_CLAIM_TEXT not in res_json.answer  # all cited sentences failed
    assert any(
        f.flag_type == "claim_unsupported_removed" and "check_error" in f.reason
        for f in res_json.honesty_flags
    )
    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warn_msgs
    assert all(
        "check_error: RuntimeError" in m and "SECRET_CRASH_DETAIL" not in m
        for m in warn_msgs
    )


def test_d086_unit_pairs_and_env_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    c_5mg = _chunk("c1", "Give 5 mg orally.")
    assert claim_check.claim_check_piece("Give 5 mcg [c1].", {"c1": c_5mg}) == "unit_mismatch"
    assert claim_check.claim_check_piece("Give 5 g [c1].", {"c1": c_5mg}) == "unit_mismatch"
    assert claim_check.claim_check_piece("Give 5mg [c1].", {"c1": c_5mg}) is None
    # D-088 approved assertion change: compound /kg unit != bare mg
    assert claim_check.claim_check_piece("Give 5 milligrams/kg [c1].", {"c1": c_5mg}) == (
        "unit_mismatch"
    )

    c_500 = _chunk("c1", "Administer 500-mg tablet twice daily.")
    assert claim_check.claim_check_piece("500 mg twice daily [c1].", {"c1": c_500}) is None

    c_peds = _chunk("c1", "Weight 8 kg 3 mL suspension.")
    assert claim_check.claim_check_piece("8 kg: 3 mL [c1].", {"c1": c_peds}) is None
    assert claim_check.claim_check_piece("8 kg: 3 cc [c1].", {"c1": c_peds}) is None

    # Glued Greek mu microgram normalization
    c_mcg = _chunk("c1", "Give 500 micrograms daily.")
    assert claim_check.claim_check_piece("Give 500\u03bcg daily [c1].", {"c1": c_mcg}) is None

    # Env switch CLAIM_CHECK_UNIT_PAIRS=false disables only unit pair check
    try:
        monkeypatch.setenv("CLAIM_CHECK_UNIT_PAIRS", "false")
        importlib.reload(claim_check)
        assert claim_check.CLAIM_CHECK_UNIT_PAIRS is False
        assert claim_check.claim_check_piece("Give 5 mcg [c1].", {"c1": c_5mg}) is None
        assert claim_check.claim_check_piece("Give 999 mcg [c1].", {"c1": c_5mg}) == (
            "number_missing"
        )
    finally:
        monkeypatch.delenv("CLAIM_CHECK_UNIT_PAIRS", raising=False)
        importlib.reload(claim_check)


def test_d088_cyp_whitespace_compound_units_nl_links_ranges_and_validation() -> None:
    # 1. CYP normaliser must NOT join trailing numbers
    c_cyp3a = _chunk("c1", "Avoid strong CYP3A inhibitors; usual dose 10 mg.")
    assert (
        claim_check.claim_check_piece("With CYP3A 50 mg daily [c1].", {"c1": c_cyp3a}) is not None
    )
    assert claim_check.claim_check_piece("With CYP2C 19 mg [c1].", {"c1": c_cyp3a}) is not None
    assert claim_check.claim_check_piece("CYP3A inhibitors [c1].", {"c1": c_cyp3a}) is None

    # 2. Whitespace collapsing (incl. tabs) + hyphen-space equivalence before family match
    c_dm2 = _chunk("c1", "Indicated in type 2 diabetes mellitus.")
    assert claim_check.claim_check_piece("Use in type  1 diabetes [c1].", {"c1": c_dm2}) == (
        "token_conflict"
    )
    assert claim_check.claim_check_piece("Use in type\t1 diabetes [c1].", {"c1": c_dm2}) == (
        "token_conflict"
    )

    # 3. Compound units (value, base_unit, denominators) + daily->/day + ignored /dose
    assert (
        claim_check.claim_check_piece("10 mg/kg [c1].", {"c1": _chunk("c1", "10 mg daily.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("10 mg per kg [c1].", {"c1": _chunk("c1", "10 mg.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("10 mg [c1].", {"c1": _chunk("c1", "10 mg/kg.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("5 mg/mL [c1].", {"c1": _chunk("c1", "5 mg.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("30 mg/day [c1].", {"c1": _chunk("c1", "30 mg/kg/day.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("10 mg/kg/day [c1].", {"c1": _chunk("c1", "10 mg/kg/day.")})
        is None
    )
    # D-089/D-090: "daily" is a frequency word; time denoms compared only if both state one
    assert (
        claim_check.claim_check_piece("500 mg daily [c1].", {"c1": _chunk("c1", "500 mg/day.")})
        is None
    )
    assert (
        claim_check.claim_check_piece(
            "zinc 20 mg daily for 14 days [c1].",
            {"c1": _chunk("c1", "zinc 20 mg/day for 14 days.")},
        )
        is None
    )
    assert (
        claim_check.claim_check_piece(
            "4,000 mg in 24 hours [c1].", {"c1": _chunk("c1", "more than 4,000 mg.")}
        )
        is None
    )
    assert (
        claim_check.claim_check_piece("10 mg/kg/day [c1].", {"c1": _chunk("c1", "10 mg/kg.")})
        is None
    )
    assert (
        claim_check.claim_check_piece("10 mg/kg/day [c1].", {"c1": _chunk("c1", "10 mg/day.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("500 mg/d [c1].", {"c1": _chunk("c1", "500 mg/day.")})
        is None
    )
    assert (
        claim_check.claim_check_piece(
            "40 mg daily [c1].", {"c1": _chunk("c1", "40 mg morning oral dosing.")}
        )
        is None
    )
    assert (
        claim_check.claim_check_piece(
            "20 mg daily [c1].", {"c1": _chunk("c1", "20 mg once daily.")}
        )
        is None
    )
    assert (
        claim_check.claim_check_piece(
            "8 mmol/L over 24 hours [c1].", {"c1": _chunk("c1", "8 mmol/L per 24 hours.")}
        )
        is None
    )
    assert (
        claim_check.claim_check_piece("5 mg/h [c1].", {"c1": _chunk("c1", "5 mg/day.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("2 mcg/kg/min [c1].", {"c1": _chunk("c1", "2 mcg/kg/min.")})
        is None
    )
    assert (
        claim_check.claim_check_piece("500 mg/dose [c1].", {"c1": _chunk("c1", "500 mg.")})
        is None
    )

    # 4. Raw Unicode Nl (e.g. U+216B) adds UNPARSED before NFKC
    assert (
        claim_check.claim_check_piece("Give \u216b mg [c1].", {"c1": _chunk("c1", "Give xii mg.")})
        == "number_missing"
    )

    # 6. Strip markdown links/images keeping their text
    c_3_8 = _chunk("c1", "Give 3 mL for 8 kg.")
    assert claim_check.claim_check_piece("Give 3[](x)8 mg [c1].", {"c1": c_3_8}) is not None

    # 7. Range endpoints both paired with unit
    c_range = _chunk("c1", "Start 250 mg, or 500 mcg.")
    assert claim_check.claim_check_piece("250-500 mcg [c1].", {"c1": c_range}) == "unit_mismatch"

    # 8. Expanded diabetes_type & GLP1 synonyms
    c_dm1 = _chunk("c1", "Approved in type 1 diabetes.")
    for t1_phrase in (
        "type-1 diabetes [c1].",
        "type 1 diabetic adults [c1].",
        "IDDM adults [c1].",
    ):
        assert claim_check.claim_check_piece(t1_phrase, {"c1": c_dm2}) == "token_conflict"
    assert claim_check.claim_check_piece("type II DM adults [c1].", {"c1": c_dm1}) == (
        "token_conflict"
    )
    c_glp = _chunk("c1", "GLP-1 agonists improve glycemic control.")
    assert claim_check.claim_check_piece("GLP1 agonists [c1].", {"c1": c_glp}) is None

    # 9. Expanded dose units (mgs, ng, umol) while IU != units
    assert (
        claim_check.claim_check_piece("500 mgs [c1].", {"c1": _chunk("c1", "500 mcg.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("5 ng [c1].", {"c1": _chunk("c1", "5 mg.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("5 \u00b5mol [c1].", {"c1": _chunk("c1", "5 mmol.")})
        == "unit_mismatch"
    )
    assert (
        claim_check.claim_check_piece("100 IU [c1].", {"c1": _chunk("c1", "100 units.")})
        == "unit_mismatch"
    )

    # 11. Validation rejects empty-after-normalisation and duplicate entries across groups
    with pytest.raises(ValueError, match="empty"):
        claim_check._validate_string_list_payload({"version": 1, "items": ["**"]})
    with pytest.raises(ValueError, match="duplicate"):
        claim_check._validate_group_mapping_payload(
            {"version": 1, "groups": {"mg": ["mg"], "g": ["mg"]}}
        )
    with pytest.raises(ValueError, match="duplicate"):
        claim_check._validate_token_families_payload(
            {"version": 1, "families": {"f": [["dup"], ["dup"]]}}
        )
    assert claim_check.extract_number_values("2,500.50 mg") == {"2500.5"}
    assert claim_check.extract_number_values(".5 mg vs 0.50 mg vs 2.0 g") == {"0.5", "2"}
    assert claim_check.extract_number_values("½ tablet and 1/2 tablet") == {"0.5"}
    assert claim_check.extract_number_values("1½ tablets") == {"1.5"}
    assert claim_check.extract_number_values("¼ or 3/4") == {"0.25", "0.75"}
    # Combo drug strengths / BP remain distinct numbers rather than becoming decimals
    assert claim_check.extract_number_values("Vildagliptin/metformin 50/500 mg") == {"50", "500"}
    assert claim_check.extract_number_values("Range 5-10 mg, 5\u201310 mg, or 5 to 10 mg") == {
        "5",
        "10",
    }


@pytest.mark.parametrize(
    ("sentence", "passage", "expected"),
    [
        ("5 mcg/kg/hour [c1].", "5 mcg/kg/min.", "unit_mismatch"),
        ("5 mcg/kg/minute [c1].", "5 mcg/kg/h.", "unit_mismatch"),
        ("5 mcg/kg per min [c1].", "5 mcg/kg/h.", "unit_mismatch"),
        ("4 units/hour [c1].", "4 units/day.", "unit_mismatch"),
        ("5 mg per hr [c1].", "5 mg/min.", "unit_mismatch"),
        ("5 mg/hrs [c1].", "5 mg/min.", "unit_mismatch"),
        ("15 mg/day [c1].", "15 mg/week.", "unit_mismatch"),
        ("15 mg/week [c1].", "15 mg/day.", "unit_mismatch"),
        ("10 mg/kg/h [c1].", "10 mg/kg/24 h.", "unit_mismatch"),
        ("10 mg/m2/day [c1].", "10 mg/m2/week.", "unit_mismatch"),
        ("15 mg/day [c1].", "15 mg once weekly.", "unit_mismatch"),
        ("15 mg daily [c1].", "15 mg once weekly.", "unit_mismatch"),
        ("5 mg/dL [c1].", "5 mg/day.", "unit_mismatch"),
        ("between 5 and 10 mg/kg [c1].", "5 mg and 10 mg/kg.", "unit_mismatch"),
        ("10 mg/kg/day [c1].", "10 mg/kg.", None),
        ("15 mg once weekly [c1].", "15 mg/week.", None),
        ("20 mg daily [c1].", "20 mg/day.", None),
    ],
)
def test_d091_complete_time_denominators_fail_closed_and_weekly(
    sentence: str,
    passage: str,
    expected: str | None,
) -> None:
    assert claim_check.claim_check_piece(sentence, {"c1": _chunk("c1", passage)}) == expected


@pytest.mark.parametrize(
    ("sentence", "passage", "expected"),
    [
        ("70 mL/kg [c1].", "70 mL/kg per age schedule.", None),
        ("70 mL/kg per protocol [c1].", "70 mL/kg.", "unit_mismatch"),
        ("5 mg/dL [c1].", "5 mg/day.", "unit_mismatch"),
        ("5 mg/day [c1].", "5 mg/dL.", "unit_mismatch"),
    ],
)
def test_d092_per_unknown_word_sentence_side_only(
    sentence: str,
    passage: str,
    expected: str | None,
) -> None:
    assert claim_check.claim_check_piece(sentence, {"c1": _chunk("c1", passage)}) == expected


@pytest.mark.parametrize(
    ("sentence", "passage", "expected"),
    [
        ("Give 15 mg daily; check FBC weekly [c1].", "15 mg once weekly.", "unit_mismatch"),
        ("15 mg every day, not weekly [c1].", "15 mg once weekly.", "unit_mismatch"),
        ("5 mcg/kg per-hour [c1].", "5 mcg/kg/min.", "unit_mismatch"),
        ("15 mg/kg/dose/hour [c1].", "15 mg/kg/day.", "unit_mismatch"),
        ("15 mg per kg body weight per hour [c1].", "15 mg/kg/day.", "unit_mismatch"),
        ("15 mg/kg/hour [c1].", "15 mg per kg body weight per day.", "unit_mismatch"),
        ("1 mg/kg [c1].", "On day 1 and 10 mg/kg thereafter.", "unit_mismatch"),
        ("5 mcg/kg hourly [c1].", "5 mcg/kg/min.", "unit_mismatch"),
        ("20 mg daily [c1].", "20 mg/day.", None),
        ("40 mg daily [c1].", "40 mg morning oral dosing.", None),
        ("10 mg/kg/day [c1].", "10 mg/kg.", None),
        ("70 mL/kg [c1].", "70 mL/kg per age schedule.", None),
    ],
)
def test_d093_anchored_time_hints_per_hyphen_dose_continue_kg_bw_and_between_and(
    sentence: str,
    passage: str,
    expected: str | None,
) -> None:
    assert claim_check.claim_check_piece(sentence, {"c1": _chunk("c1", passage)}) == expected


def test_2e_number_words_and_multipliers() -> None:
    assert claim_check.extract_number_values("five hundred mg") == {"500"}
    assert claim_check.extract_number_values("one thousand mg") == {"1000"}
    assert claim_check.extract_number_values("two hundred and fifty") == {"250"}
    assert claim_check.extract_number_values("twenty-five mg") == {"25"}
    assert claim_check.extract_number_values("two lakh cases") == {"200000"}
    assert claim_check.extract_number_values("1.5 million units") == {"1500000"}
    assert claim_check.extract_number_values("half the dose") == {"0.5"}
    # D-084 trimmed quantity list excludes ordinals, -fold words, plurals, single/double, etc.
    for excluded in (
        "first and second dose",
        "twofold increase",
        "third trimester",
        "single",
        "double",
        "triple",
        "quadruple",
        "halve the dose",
        "dozens of tablets",
        "couple of days",
        "hundreds",
        "thousands",
        "lakhs",
        "millions",
    ):
        assert claim_check.extract_number_values(excluded) == set(), excluded


def test_d084_non_value_quantity_words_kept_without_matching_digits() -> None:
    chunks = [_chunk("c1", "Administer medication orally and monitor renal function.")]
    for sentence in (
        "a single dose [c1]",
        "double-check renal function [c1]",
        "thousands of patients [c1]",
    ):
        sync_out, sync_flags = gate_answer_text(sentence, chunks, statement_gate=True)
        stream_out, stream_flags = _stream_chars(sentence, chunks)
        assert sync_out == sentence
        assert stream_out == sentence
        assert sync_flags == []
        assert stream_flags == []


def test_2f_allowlisted_biomarkers_not_treated_as_missing_numbers() -> None:
    c1 = _chunk("c1", "Consider SGLT2 therapy in T2DM with HbA1c monitoring and CYP3A4 check.")
    chunk_map = {"c1": c1}
    assert (
        claim_check.claim_check_piece(
            "Consider SGLT2 therapy in T2DM with HbA1c monitoring and CYP3A4 check [c1].",
            chunk_map,
        )
        is None
    )

    # D-087 token-family conflict rule: conflict -> token_conflict; no family in passage -> kept
    c_dm2 = _chunk("c_dm2", "Management applies to type 2 diabetes mellitus.")
    assert (
        claim_check.claim_check_piece("Use insulin in type 1 diabetes [c_dm2].", {"c_dm2": c_dm2})
        == "token_conflict"
    )
    assert (
        claim_check.claim_check_piece("First-line in T2DM [c_dm2].", {"c_dm2": c_dm2}) is None
    )

    c_b12 = _chunk("c_b12", "Monitor vitamin B 12 at 2 to 3 year intervals.")
    assert (
        claim_check.claim_check_piece(
            "Check vitamin B12 at 2 to 3 year intervals [c_b12].", {"c_b12": c_b12}
        )
        is None
    )

    c_sema = _chunk(
        "c_sema",
        (
            "Titrate gradually to reduce nausea; discontinue immediately "
            "if acute pancreatitis is suspected."
        ),
    )
    assert (
        claim_check.claim_check_piece(
            "Escalate GLP-1 RA doses gradually [c_sema].", {"c_sema": c_sema}
        )
        is None
    )

    c_cyp = _chunk("c_cyp", "Metabolized predominantly by CYP2D6.")
    assert (
        claim_check.claim_check_piece("Avoid CYP3A4 inhibitors [c_cyp].", {"c_cyp": c_cyp})
        == "token_conflict"
    )

    c_no_sglt = _chunk("c_ns", "Monitor renal function prior to therapy.")
    assert (
        claim_check.claim_check_piece(
            "SGLT2 inhibitors require monitoring [c_ns].", {"c_ns": c_no_sglt}
        )
        is None
    )

    c_hba1c = _chunk("c_hba1c", "Target HbA1c < 7% in most adults.")
    assert (
        claim_check.claim_check_piece("Aim for HbA1c below 7 [c_hba1c].", {"c_hba1c": c_hba1c})
        is None
    )


def test_egfr_22_triggers_both_reasons_and_records_detail() -> None:
    chunks = [_chunk("c1", "Contraindicated when eGFR < 30 mL/min/1.73 m².")]
    text = (
        "Metformin is cleared renally at eGFR < 30 mL/min/1.73 m² [c1].\n"
        "In this patient with eGFR 22, metformin is contraindicated [c1]."
    )
    sync_out, sync_flags = gate_answer_text(text, chunks, statement_gate=True)
    stream_out, stream_flags = _stream_chars(text, chunks)

    assert sync_out == stream_out
    assert sync_out == (
        "Metformin is cleared renally at eGFR < 30 mL/min/1.73 m² [c1].\n"
        f"{REMOVED_UNSUPPORTED_CLAIM_TEXT}"
    )
    assert [f.flag_type for f in sync_flags] == ["claim_unsupported_removed"]
    assert "number_missing, patient_wording" in sync_flags[0].reason
    assert [(f.flag_type, f.reason) for f in sync_flags] == [
        (f.flag_type, f.reason) for f in stream_flags
    ]


def test_patient_directed_wording_rules_and_excluded_phrase() -> None:
    c1 = _chunk("c1", "Administer with meals to reduce GI upset.")
    chunk_map = {"c1": c1}
    assert (
        claim_check.claim_check_piece("The patient should take it with meals [c1].", chunk_map)
        is None
    )
    assert (
        claim_check.claim_check_piece("These patients require caution [c1].", chunk_map) is None
    )
    assert (
        claim_check.claim_check_piece("Monitor your patients closely [c1].", chunk_map) is None
    )
    for bad_phrase in (
        "This patient requires monitoring [c1].",
        "Check this patient's renal function [c1].",
        "Your patient may develop nausea [c1].",
        "In your patient's chart document baseline [c1].",
        "Avoid for this patient [c1].",
        "Contraindicated in this patient [c1].",
        "Avoid in this case [c1].",
        "Proceed with caution in your case [c1].",
    ):
        assert claim_check.claim_check_piece(bad_phrase, chunk_map) == "patient_wording"

    # D-083: FDA label plural phrasing ("these patients") is kept when numbers match
    fda_chunk = _chunk(
        "c1",
        "Not recommended in patients with eGFR between 30 and less than 45 mL/min/1.73 m².",
    )
    fda_sentence = (
        "Sitagliptin/metformin is not recommended in patients with an eGFR between "
        "30 and less than 45 mL/min/1.73 m² because these patients require a lower dosage [c1]"
    )
    sync_out, sync_flags = gate_answer_text(fda_sentence, [fda_chunk], statement_gate=True)
    stream_out, stream_flags = _stream_chars(fda_sentence, [fda_chunk])
    assert sync_out == fda_sentence
    assert stream_out == fda_sentence
    assert sync_flags == []
    assert stream_flags == []


def test_per_subpart_isolation_cannot_borrow_across_clauses() -> None:
    chunks = [
        _chunk("c1", "Initial adult dose is 500 mg."),
        _chunk("c2", "Maximum dose is 1000 mg."),
    ]
    good = "Start 500 mg [c1] and do not exceed 1000 mg [c2]."
    good_sync, good_flags = gate_answer_text(good, chunks, statement_gate=True)
    good_stream, _ = _stream_chars(good, chunks)
    assert good_sync == good
    assert good_stream == good
    assert good_flags == []

    # Swapped citations: c1 lacks 1000, c2 lacks 500 -> sub-part fails isolation
    swapped = "Start 1000 mg [c1] and reduce to 500 mg [c2]."
    bad_sync, bad_flags = gate_answer_text(
        f"Start 500 mg [c1].\n{swapped}", chunks, statement_gate=True
    )
    bad_stream, _ = _stream_chars(f"Start 500 mg [c1].\n{swapped}", chunks)
    assert bad_sync == bad_stream
    assert bad_sync == f"Start 500 mg [c1].\n{REMOVED_UNSUPPORTED_CLAIM_TEXT}"
    assert [f.flag_type for f in bad_flags] == ["claim_unsupported_removed"]


def test_table_rows_withheld_header_and_marker_priority_parity() -> None:
    chunks = [_chunk("c1", "Give 8 kg child 3 mL twice daily.")]

    # Kept neutral header; data row failing claim check gets padded unsupported-claim marker
    tbl = (
        "| Weight | Dose |\n"
        "|---|---|\n"
        "| 8 kg | 3 mL twice daily [c1] |\n"
        "| 12 kg | 4.5 mL twice daily [c1] |"
    )
    sync_tbl, sync_flags = gate_answer_text(tbl, chunks, statement_gate=True)
    stream_tbl, stream_flags = _stream_chars(tbl, chunks)
    assert sync_tbl == stream_tbl
    assert sync_tbl == (
        "| Weight | Dose |\n"
        "|---|---|\n"
        "| 8 kg | 3 mL twice daily [c1] |\n"
        f"| {REMOVED_UNSUPPORTED_CLAIM_TEXT} | |"
    )
    assert [f.flag_type for f in sync_tbl_flags(sync_flags)] == ["claim_unsupported_removed"]
    assert [f.flag_type for f in stream_flags] == ["claim_unsupported_removed"]

    # D-070 withheld-header table rule when header itself fails claim check
    hdr_bad = (
        "Intro for 8 kg [c1].\n"
        "| Weight | Dose 99 kg [c1] |\n"
        "|---|---|\n"
        "| 8 kg | 3 mL [c1] |"
    )
    sync_hdr, hdr_flags = gate_answer_text(hdr_bad, chunks, statement_gate=True)
    stream_hdr, stream_hdr_flags = _stream_chars(hdr_bad, chunks)
    assert sync_hdr == stream_hdr
    assert sync_hdr == f"Intro for 8 kg [c1].\n{REMOVED_UNSUPPORTED_CLAIM_TEXT}"
    assert [f.flag_type for f in hdr_flags] == ["claim_unsupported_removed"]
    assert [f.flag_type for f in stream_hdr_flags] == ["claim_unsupported_removed"]

    # Priority: dose > claim > statement inside one withheld run
    mixed_dose = (
        "Intro for 8 kg [c1].\n"
        "Give 999 mg daily.\n"
        "Give 99 mg [c1].\n"
        "Tail for 8 kg [c1]."
    )
    mixed_claim = (
        "Intro for 8 kg [c1].\n"
        "Uncited clinical remark.\n"
        "Give 99 mg [c1].\n"
        "Tail for 8 kg [c1]."
    )
    out_dose, _ = gate_answer_text(mixed_dose, chunks, statement_gate=True)
    out_claim, _ = gate_answer_text(mixed_claim, chunks, statement_gate=True)
    assert REMOVED_UNCITED_DOSE_TEXT in out_dose
    assert REMOVED_UNSUPPORTED_CLAIM_TEXT in out_claim
    assert REMOVED_UNCITED_STATEMENT_TEXT not in out_claim


def sync_tbl_flags(flags: list[Any]) -> list[Any]:
    return flags


def test_env_switches_only_exact_trimmed_false_disables(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [_chunk("c1", "Give 500 mg daily.")]
    chunk_map = {"c1": chunks[0]}
    try:
        # "FALSE" does NOT disable
        monkeypatch.setenv("CLAIM_CHECK_NUMBERS", "FALSE")
        monkeypatch.setenv("CLAIM_CHECK_PATIENT_WORDING", " 0 ")
        importlib.reload(claim_check)
        assert claim_check.CLAIM_CHECK_NUMBERS is True
        assert claim_check.CLAIM_CHECK_PATIENT_WORDING is True

        # Exact trimmed "false" disables numbers + unit pairs when testing number toggle
        monkeypatch.setenv("CLAIM_CHECK_NUMBERS", " false ")
        monkeypatch.setenv("CLAIM_CHECK_UNIT_PAIRS", "false")
        monkeypatch.setenv("CLAIM_CHECK_PATIENT_WORDING", "true")
        importlib.reload(claim_check)
        assert claim_check.claim_check_piece("Give 999 mg [c1].", chunk_map) is None
        assert (
            claim_check.claim_check_piece("Give 999 mg for this patient [c1].", chunk_map)
            == "patient_wording"
        )

        # Numbers disabled alone still leaves unit pair check active
        monkeypatch.setenv("CLAIM_CHECK_UNIT_PAIRS", "true")
        importlib.reload(claim_check)
        assert claim_check.claim_check_piece("Give 999 mg [c1].", chunk_map) == "unit_mismatch"

        # Exact trimmed "false" disables patient wording only
        monkeypatch.setenv("CLAIM_CHECK_NUMBERS", "true")
        monkeypatch.setenv("CLAIM_CHECK_PATIENT_WORDING", "false")
        importlib.reload(claim_check)
        assert (
            claim_check.claim_check_piece("Avoid in this patient [c1].", chunk_map) is None
        )
        assert (
            claim_check.claim_check_piece("Give 999 mg for this patient [c1].", chunk_map)
            == "number_missing, unit_mismatch"
        )
    finally:
        monkeypatch.delenv("CLAIM_CHECK_NUMBERS", raising=False)
        monkeypatch.delenv("CLAIM_CHECK_PATIENT_WORDING", raising=False)
        monkeypatch.delenv("CLAIM_CHECK_UNIT_PAIRS", raising=False)
        importlib.reload(claim_check)


@pytest.mark.parametrize(
    "bad_filename",
    [
        "non_quantity_phrases.json",
        "frequency_equivalents.json",
        "patient_directed_phrases.json",
        "patient_phrase_exceptions.json",
        "dose_units.json",
        "token_families.json",
    ],
)
def test_data_load_error_fails_closed_with_single_safe_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    bad_filename: str,
) -> None:
    bad_dir = tmp_path / "bad_claim_data"
    bad_dir.mkdir()
    real_dir = Path(__file__).resolve().parents[1] / "claim_data"
    for p in real_dir.glob("*.json"):
        (bad_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    # Corrupt ONLY the parametrised file so every data file triggers fail-closed independently
    (bad_dir / bad_filename).write_text("{not-json", encoding="utf-8")

    c1 = _chunk("c1", "Give 500 mg daily.")
    secret_query_text = "In this patient with eGFR 500 mg [c1]."

    try:
        monkeypatch.setattr(claim_check.resources, "files", lambda _pkg: bad_dir)
        with caplog.at_level(logging.WARNING, logger="orchestrator.claim_check"):
            caplog.clear()
            claim_check._load_claim_data()
            reason = claim_check.claim_check_piece(secret_query_text, {"c1": c1})
            kind = classify_statement_piece(
                secret_query_text, dose_flag=None, chunk_map={"c1": c1}
            )
            assert claim_check._DATA_LOAD_ERROR is True
            assert reason == "data_load_error"
            assert kind == "WITHHOLD_CLAIM"

            # Also verify schema/version validation fails closed on the same file
            (bad_dir / bad_filename).write_text(json.dumps({"version": 2}), encoding="utf-8")
            claim_check._load_claim_data()
            assert claim_check._DATA_LOAD_ERROR is True
            assert claim_check.claim_check_piece(secret_query_text, {"c1": c1}) == "data_load_error"

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2
        for rec in warnings:
            msg = rec.getMessage()
            assert "data_load_error" in msg
            assert "500" not in msg
            assert "eGFR" not in msg
    finally:
        monkeypatch.undo()
        claim_check._load_claim_data()
        assert claim_check._DATA_LOAD_ERROR is False
