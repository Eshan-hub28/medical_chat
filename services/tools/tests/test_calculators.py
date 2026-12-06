"""Unit & boundary tests for all 14 deterministic P1 medical calculators."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError
from tools.calculators import CALCULATOR_REGISTRY, list_calculators, run_calculator


def test_registry_has_exactly_14_p1_calculators() -> None:
    expected = {
        "bmi",
        "bsa",
        "egfr",
        "crcl",
        "map",
        "anion_gap",
        "corrected_calcium",
        "gcs",
        "apgar",
        "glasgow_blatchford",
        "cha2ds2_vasc",
        "has_bled",
        "child_pugh",
        "meld",
    }
    assert set(CALCULATOR_REGISTRY.keys()) == expected
    catalog = list_calculators()
    assert len(catalog) == 14
    for item in catalog:
        assert item.clinical_signoff_status == "pending_clinician_signoff"


def _assert_contract(res, expected_id: str) -> None:
    assert res.calculator_id == expected_id
    assert res.clinical_signoff_status == "pending_clinician_signoff"
    assert res.published_reference
    assert res.formula_working
    assert res.disclaimer


def test_bmi_worked_example_and_boundaries() -> None:
    res = run_calculator("bmi", {"weight_kg": 70.0, "height_cm": 175.0})
    _assert_contract(res, "bmi")
    assert res.result_value == pytest.approx(22.86, abs=0.01)
    assert res.unit == "kg/m^2"
    assert "70.0 / (1.7500)^2" in res.formula_working

    with pytest.raises(ValidationError):
        run_calculator("bmi", {"weight_kg": -5.0, "height_cm": 175.0})


def test_bsa_mosteller_worked_example() -> None:
    # Mosteller example: 170 cm, 70 kg -> sqrt(11900 / 3600) = 1.8181 -> 1.82
    res = run_calculator("bsa", {"weight_kg": 70.0, "height_cm": 170.0})
    _assert_contract(res, "bsa")
    assert res.result_value == pytest.approx(1.82, abs=0.01)
    assert res.unit == "m^2"


def test_egfr_ckd_epi_2021_worked_examples() -> None:
    # 55-year-old female with SCr 0.9 mg/dL:
    # 142 * (0.9/0.7)^-1.200 * 0.9938^55 * 1.012 = 75.5 mL/min/1.73m^2
    res_f = run_calculator(
        "egfr", {"serum_creatinine_mg_dl": 0.9, "age_years": 55, "sex": "female"}
    )
    _assert_contract(res_f, "egfr")
    assert res_f.result_value == pytest.approx(75.5, abs=0.2)
    assert "KDIGO G2" in res_f.interpretation

    # 60-year-old male with SCr 0.8 mg/dL (below kappa 0.9):
    # 142 * (0.8/0.9)^-0.302 * 0.9938^60 = 101.6
    res_m = run_calculator(
        "egfr", {"serum_creatinine_mg_dl": 0.8, "age_years": 60, "sex": "male"}
    )
    assert res_m.result_value == pytest.approx(101.6, abs=0.3)

    with pytest.raises(ValidationError):
        run_calculator("egfr", {"serum_creatinine_mg_dl": 1.0, "age_years": 12, "sex": "male"})


def test_crcl_cockcroft_gault_worked_example() -> None:
    # 65yo female, 60 kg, SCr 1.2 -> ((75*60)/(72*1.2))*0.85 = 44.27 -> 44.3
    res = run_calculator(
        "crcl",
        {"age_years": 65, "weight_kg": 60.0, "serum_creatinine_mg_dl": 1.2, "sex": "female"},
    )
    _assert_contract(res, "crcl")
    assert res.result_value == pytest.approx(44.3, abs=0.1)


def test_map_worked_example_and_validation() -> None:
    # 120/80 -> (120 + 160)/3 = 93.3
    res = run_calculator("map", {"systolic_bp_mmhg": 120, "diastolic_bp_mmhg": 80})
    _assert_contract(res, "map")
    assert res.result_value == pytest.approx(93.3, abs=0.1)

    with pytest.raises(ValidationError):
        run_calculator("map", {"systolic_bp_mmhg": 70, "diastolic_bp_mmhg": 90})


def test_anion_gap_worked_example() -> None:
    # Na 140, Cl 102, HCO3 24 -> 14 mEq/L
    res = run_calculator(
        "anion_gap", {"sodium_meq_l": 140, "chloride_meq_l": 102, "bicarbonate_meq_l": 24}
    )
    _assert_contract(res, "anion_gap")
    assert res.result_value == 14.0
    assert "Elevated" in res.interpretation


def test_corrected_calcium_payne_worked_example() -> None:
    # Measured Ca 7.6, Albumin 2.5 -> 7.6 + 0.8*(4.0 - 2.5) = 8.8
    res = run_calculator(
        "corrected_calcium", {"measured_calcium_mg_dl": 7.6, "serum_albumin_g_dl": 2.5}
    )
    _assert_contract(res, "corrected_calcium")
    assert res.result_value == pytest.approx(8.8, abs=0.01)


def test_gcs_worked_example_and_bounds() -> None:
    res = run_calculator("gcs", {"eye_response": 2, "verbal_response": 2, "motor_response": 4})
    _assert_contract(res, "gcs")
    assert res.result_value == 8
    assert "Severe" in res.interpretation

    with pytest.raises(ValidationError):
        run_calculator("gcs", {"eye_response": 5, "verbal_response": 5, "motor_response": 6})


def test_apgar_worked_example() -> None:
    res = run_calculator(
        "apgar",
        {"appearance": 1, "pulse": 2, "grimace": 2, "activity": 2, "respiration": 2},
    )
    _assert_contract(res, "apgar")
    assert res.result_value == 9
    assert "Reassuring" in res.interpretation


def test_glasgow_blatchford_worked_examples() -> None:
    low_risk = run_calculator(
        "glasgow_blatchford",
        {
            "urea_mmol_l": 5.0,
            "hemoglobin_g_dl": 13.5,
            "systolic_bp_mmhg": 120,
            "heart_rate_bpm": 80,
            "sex": "male",
        },
    )
    _assert_contract(low_risk, "glasgow_blatchford")
    assert low_risk.result_value == 0

    high_risk = run_calculator(
        "glasgow_blatchford",
        {
            "bun_mg_dl": 30.0,  # ~10.71 mmol/L -> 4 pts
            "hemoglobin_g_dl": 9.2,  # 6 pts
            "systolic_bp_mmhg": 95,  # 2 pts
            "heart_rate_bpm": 112,  # 1 pt
            "sex": "female",
            "melena": True,  # 1 pt
            "syncope": True,  # 2 pts
        },
    )
    assert high_risk.result_value == 16
    assert "High risk" in high_risk.interpretation

    with pytest.raises(ValidationError):
        run_calculator(
            "glasgow_blatchford",
            {"hemoglobin_g_dl": 12.0, "systolic_bp_mmhg": 110, "heart_rate_bpm": 80, "sex": "male"},
        )


def test_cha2ds2_vasc_worked_example() -> None:
    # 76yo female (+2 age, +1 female) with HTN (+1) and DM (+1) = 5
    res = run_calculator(
        "cha2ds2_vasc",
        {"age_years": 76, "sex": "female", "hypertension": True, "diabetes": True},
    )
    _assert_contract(res, "cha2ds2_vasc")
    assert res.result_value == 5
    assert "anticoagulation indicated" in res.interpretation


def test_has_bled_worked_example() -> None:
    res = run_calculator(
        "has_bled",
        {
            "hypertension_uncontrolled": True,
            "age_over_65": True,
            "antiplatelet_or_nsaid": True,
        },
    )
    _assert_contract(res, "has_bled")
    assert res.result_value == 3
    assert "High bleeding risk" in res.interpretation


def test_child_pugh_worked_example() -> None:
    # Bili 2.5 (2) + Albumin 2.6 (3) + INR 1.9 (2) + mild ascites (2) + G1-2 enceph (2) = 11
    res = run_calculator(
        "child_pugh",
        {
            "total_bilirubin_mg_dl": 2.5,
            "serum_albumin_g_dl": 2.6,
            "inr": 1.9,
            "ascites": "mild_or_controlled",
            "encephalopathy": "grade_1_2",
        },
    )
    _assert_contract(res, "child_pugh")
    assert res.result_value == 11
    assert "Class C" in res.interpretation


def test_meld_and_meld_na_worked_example() -> None:
    # Classic MELD: Bili 3.0, INR 1.5, Cr 2.0
    expected_raw = 3.78 * math.log(3.0) + 11.2 * math.log(1.5) + 9.57 * math.log(2.0) + 6.43
    res = run_calculator(
        "meld",
        {"total_bilirubin_mg_dl": 3.0, "inr": 1.5, "serum_creatinine_mg_dl": 2.0},
    )
    _assert_contract(res, "meld")
    assert res.result_value == round(expected_raw)

    # Dialysis sets Cr = 4.0 and Na = 128 adds MELD-Na correction
    res_na = run_calculator(
        "meld",
        {
            "total_bilirubin_mg_dl": 3.0,
            "inr": 1.5,
            "serum_creatinine_mg_dl": 1.2,
            "dialysis_twice_past_week": True,
            "serum_sodium_meq_l": 128.0,
        },
    )
    assert res_na.result_value >= 25
    assert "MELD-Na" in res_na.interpretation


def test_unknown_calculator_raises_key_error() -> None:
    with pytest.raises(KeyError):
        run_calculator("does_not_exist", {})
