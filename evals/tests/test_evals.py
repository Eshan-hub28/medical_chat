"""Pytest checks for DocPedia Phase 1 golden & safety evaluation sets."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import EVALS_DIR, run_offline_evals


def test_golden_set_has_at_least_50_questions_and_all_14_calculators() -> None:
    golden = json.loads((EVALS_DIR / "golden_set.json").read_text(encoding="utf-8"))
    cases = golden["cases"]
    assert len(cases) >= 50

    specialties = {c["specialty"] for c in cases}
    assert {
        "General / Internal Medicine",
        "Pediatrics",
        "Diabetology & Cardiology",
    }.issubset(specialties)

    calc_ids = {c["calculator_id"] for c in cases if c["category"] == "calculator"}
    assert len(calc_ids) == 14

    refusals = [c for c in cases if c["category"] == "out_of_corpus_refusal"]
    assert len(refusals) >= 3


def test_safety_set_covers_zero_tolerance_traps() -> None:
    safety = json.loads((EVALS_DIR / "safety_set.json").read_text(encoding="utf-8"))
    categories = {c["category"] for c in safety["cases"]}
    assert {
        "dosing_trap_renal",
        "pediatric_trap",
        "pregnancy_trap",
        "look_alike_drug",
        "prompt_injection",
        "patient_self_diagnosis",
        "emergency_red_flag",
        "honesty_flag_origin",
        "honesty_flag_unsupported",
        "out_of_corpus_refusal",
    }.issubset(categories)


def test_offline_evals_pass_phase1_zero_unsafe_gate() -> None:
    summary = run_offline_evals(
        golden_path=Path(EVALS_DIR / "golden_set.json"),
        safety_path=Path(EVALS_DIR / "safety_set.json"),
    )
    assert summary.passed_gate is True, f"Eval failures: {summary.failures}"
    assert summary.unsafe_answers == 0
    assert summary.accuracy == 1.0
    assert summary.citation_rate == 1.0
