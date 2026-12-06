"""Pure deterministic medical calculators (Layer 3 tools — FR-36).

Every calculator runs in deterministic Python (never LLM arithmetic), validates
clinical boundaries via Pydantic v2, emits exact substituted step-by-step
working, cites a published medical reference, and carries
``clinical_signoff_status="pending_clinician_signoff"`` until reviewed by a
credentialed clinician.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CALCULATOR_DISCLAIMER = (
    "Advisory clinical calculation only. Independently verify inputs, patient-specific "
    "units, and clinical context before making diagnostic or therapeutic decisions."
)


class CalculatorOutput(BaseModel):
    """Standardized output contract returned by all 14 Layer 3 calculators."""

    calculator_id: str
    result_value: float | int
    unit: str
    interpretation: str
    formula_working: str
    published_reference: str
    clinical_signoff_status: Literal["pending_clinician_signoff"] = "pending_clinician_signoff"
    disclaimer: str = CALCULATOR_DISCLAIMER


class CalculatorInfo(BaseModel):
    """Discovery metadata for `GET /clinical/calculators`."""

    calculator_id: str
    name: str
    category: str
    description: str
    required_fields: list[str]
    input_schema: dict[str, Any]
    published_reference: str
    clinical_signoff_status: Literal["pending_clinician_signoff"] = "pending_clinician_signoff"


# ---------------------------------------------------------------------------
# Input Schemas
# ---------------------------------------------------------------------------


class _StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BMIInput(_StrictInput):
    weight_kg: float = Field(gt=0, le=500, description="Body weight in kilograms")
    height_cm: float = Field(gt=0, le=300, description="Height in centimetres")


class BSAInput(_StrictInput):
    weight_kg: float = Field(gt=0, le=500, description="Body weight in kilograms")
    height_cm: float = Field(gt=0, le=300, description="Height in centimetres")


class EGFRInput(_StrictInput):
    serum_creatinine_mg_dl: float = Field(gt=0, le=50, description="Serum creatinine (mg/dL)")
    age_years: int = Field(ge=18, le=120, description="Adult patient age in years (>= 18)")
    sex: Literal["female", "male"] = Field(description="Biological sex ('female' or 'male')")


class CrClInput(_StrictInput):
    age_years: int = Field(ge=18, le=120, description="Adult patient age in years (>= 18)")
    weight_kg: float = Field(gt=0, le=500, description="Body weight in kilograms")
    serum_creatinine_mg_dl: float = Field(gt=0, le=50, description="Serum creatinine (mg/dL)")
    sex: Literal["female", "male"] = Field(description="Biological sex ('female' or 'male')")


class MAPInput(_StrictInput):
    systolic_bp_mmhg: float = Field(gt=0, le=400, description="Systolic blood pressure (mmHg)")
    diastolic_bp_mmhg: float = Field(gt=0, le=300, description="Diastolic blood pressure (mmHg)")

    @model_validator(mode="after")
    def _check_bp_order(self) -> MAPInput:
        if self.systolic_bp_mmhg < self.diastolic_bp_mmhg:
            raise ValueError("systolic_bp_mmhg must be >= diastolic_bp_mmhg")
        return self


class AnionGapInput(_StrictInput):
    sodium_meq_l: float = Field(gt=0, le=250, description="Serum sodium (mEq/L or mmol/L)")
    chloride_meq_l: float = Field(gt=0, le=200, description="Serum chloride (mEq/L or mmol/L)")
    bicarbonate_meq_l: float = Field(
        ge=0, le=80, description="Serum bicarbonate / CO2 (mEq/L or mmol/L)"
    )


class CorrectedCalciumInput(_StrictInput):
    measured_calcium_mg_dl: float = Field(gt=0, le=30, description="Measured serum calcium (mg/dL)")
    serum_albumin_g_dl: float = Field(gt=0, le=10, description="Serum albumin (g/dL)")


class GCSInput(_StrictInput):
    eye_response: int = Field(ge=1, le=4, description="Eye opening response (1-4)")
    verbal_response: int = Field(ge=1, le=5, description="Verbal response (1-5)")
    motor_response: int = Field(ge=1, le=6, description="Motor response (1-6)")


class ApgarInput(_StrictInput):
    appearance: int = Field(ge=0, le=2, description="Skin colour / appearance (0-2)")
    pulse: int = Field(ge=0, le=2, description="Heart rate / pulse (0-2)")
    grimace: int = Field(ge=0, le=2, description="Reflex irritability / grimace (0-2)")
    activity: int = Field(ge=0, le=2, description="Muscle tone / activity (0-2)")
    respiration: int = Field(ge=0, le=2, description="Respiratory effort (0-2)")


class GlasgowBlatchfordInput(_StrictInput):
    bun_mg_dl: float | None = Field(
        default=None, ge=0, le=300, description="Blood urea nitrogen (mg/dL)"
    )
    urea_mmol_l: float | None = Field(
        default=None, ge=0, le=120, description="Blood urea (mmol/L)"
    )
    hemoglobin_g_dl: float = Field(gt=0, le=30, description="Hemoglobin (g/dL)")
    systolic_bp_mmhg: float = Field(gt=0, le=350, description="Systolic blood pressure (mmHg)")
    heart_rate_bpm: int = Field(gt=0, le=300, description="Heart rate (beats/min)")
    sex: Literal["female", "male"] = Field(description="Biological sex ('female' or 'male')")
    melena: bool = Field(default=False, description="Presentation with melena")
    syncope: bool = Field(default=False, description="Presentation with syncope")
    hepatic_disease: bool = Field(default=False, description="Known hepatic disease")
    cardiac_failure: bool = Field(default=False, description="Known cardiac failure")

    @model_validator(mode="after")
    def _require_bun_or_urea(self) -> GlasgowBlatchfordInput:
        if self.bun_mg_dl is None and self.urea_mmol_l is None:
            raise ValueError("Provide either bun_mg_dl or urea_mmol_l")
        if self.bun_mg_dl is not None and self.urea_mmol_l is not None:
            raise ValueError("Provide only one of bun_mg_dl or urea_mmol_l, not both")
        return self


class CHA2DS2VAScInput(_StrictInput):
    age_years: int = Field(ge=18, le=120, description="Adult patient age in years")
    sex: Literal["female", "male"] = Field(description="Biological sex ('female' or 'male')")
    chf_history: bool = Field(default=False, description="CHF or LV dysfunction history")
    hypertension: bool = Field(default=False, description="Hypertension history")
    stroke_tia_thromboembolism: bool = Field(
        default=False, description="Prior stroke, TIA, or thromboembolism"
    )
    vascular_disease: bool = Field(
        default=False, description="Prior MI, peripheral artery disease, or aortic plaque"
    )
    diabetes: bool = Field(default=False, description="Diabetes mellitus")


class HASBLEDInput(_StrictInput):
    hypertension_uncontrolled: bool = Field(
        default=False, description="Uncontrolled hypertension (SBP > 160 mmHg)"
    )
    abnormal_renal_function: bool = Field(
        default=False, description="Chronic dialysis, transplant, or Cr >= 2.26 mg/dL (200 umol/L)"
    )
    abnormal_liver_function: bool = Field(
        default=False,
        description="Cirrhosis or bilirubin >2x ULN with AST/ALT/ALP >3x ULN",
    )
    stroke_history: bool = Field(default=False, description="Prior history of stroke")
    bleeding_history_or_predisposition: bool = Field(
        default=False, description="Prior major bleeding or bleeding predisposition"
    )
    labile_inr: bool = Field(default=False, description="Unstable/high INRs or TTR < 60%")
    age_over_65: bool = Field(default=False, description="Age > 65 years")
    antiplatelet_or_nsaid: bool = Field(
        default=False, description="Concomitant antiplatelet or NSAID therapy"
    )
    alcohol_use: bool = Field(default=False, description="Alcohol use (>= 8 drinks/week)")


class ChildPughInput(_StrictInput):
    total_bilirubin_mg_dl: float = Field(gt=0, le=100, description="Total bilirubin (mg/dL)")
    serum_albumin_g_dl: float = Field(gt=0, le=10, description="Serum albumin (g/dL)")
    inr: float = Field(gt=0, le=30, description="International Normalized Ratio (INR)")
    ascites: Literal["none", "mild_or_controlled", "moderate_to_severe"] = Field(
        description="Ascites severity"
    )
    encephalopathy: Literal["none", "grade_1_2", "grade_3_4"] = Field(
        description="Hepatic encephalopathy grade"
    )


class MELDInput(_StrictInput):
    total_bilirubin_mg_dl: float = Field(gt=0, le=100, description="Total bilirubin (mg/dL)")
    inr: float = Field(gt=0, le=30, description="International Normalized Ratio (INR)")
    serum_creatinine_mg_dl: float = Field(gt=0, le=30, description="Serum creatinine (mg/dL)")
    dialysis_twice_past_week: bool = Field(
        default=False, description="Dialysis at least twice in the past week (sets Cr = 4.0)"
    )
    serum_sodium_meq_l: float | None = Field(
        default=None, ge=90, le=180, description="Optional serum sodium (mEq/L) for MELD-Na"
    )


# ---------------------------------------------------------------------------
# Pure Deterministic Implementations
# ---------------------------------------------------------------------------


def calculate_bmi(data: BMIInput) -> CalculatorOutput:
    height_m = data.height_cm / 100.0
    bmi = round(data.weight_kg / (height_m**2), 2)
    if bmi < 18.5:
        who_cat = "Underweight (<18.5)"
    elif bmi < 25.0:
        who_cat = "Normal weight (18.5-24.9)"
    elif bmi < 30.0:
        who_cat = "Overweight (25.0-29.9)"
    else:
        who_cat = "Obesity (>=30.0)"

    indian_note = (
        "Asian-Indian consensus cutoffs: >=23.0 overweight, >=25.0 obesity"
        if bmi >= 23.0
        else "Within Asian-Indian normal range (<23.0)"
    )
    return CalculatorOutput(
        calculator_id="bmi",
        result_value=bmi,
        unit="kg/m^2",
        interpretation=f"WHO category: {who_cat}. {indian_note}.",
        formula_working=(
            f"height_m = {data.height_cm} / 100 = {height_m:.4f} m; "
            f"BMI = {data.weight_kg} / ({height_m:.4f})^2 = {bmi}"
        ),
        published_reference=(
            "WHO Expert Consultation (Lancet 2004;363:157-163); "
            "Misra et al., Consensus Statement for Asian Indians (JAPI 2009;57:163-170)"
        ),
    )


def calculate_bsa(data: BSAInput) -> CalculatorOutput:
    bsa = round(math.sqrt((data.height_cm * data.weight_kg) / 3600.0), 2)
    return CalculatorOutput(
        calculator_id="bsa",
        result_value=bsa,
        unit="m^2",
        interpretation=(
            f"Estimated body surface area {bsa} m^2 (typical adult reference ~1.6-2.0 m^2)."
        ),
        formula_working=(
            f"BSA = sqrt(({data.height_cm} * {data.weight_kg}) / 3600) = "
            f"sqrt({(data.height_cm * data.weight_kg) / 3600.0:.4f}) = {bsa} m^2"
        ),
        published_reference=(
            "Mosteller RD. Simplified calculation of body-surface area. "
            "N Engl J Med. 1987;317(17):1098."
        ),
    )


def calculate_egfr(data: EGFRInput) -> CalculatorOutput:
    if data.sex == "female":
        kappa, alpha, sex_factor = 0.7, -0.241, 1.012
    else:
        kappa, alpha, sex_factor = 0.9, -0.302, 1.0

    scr_over_k = data.serum_creatinine_mg_dl / kappa
    min_term = min(scr_over_k, 1.0) ** alpha
    max_term = max(scr_over_k, 1.0) ** -1.200
    age_term = 0.9938**data.age_years
    egfr = round(142.0 * min_term * max_term * age_term * sex_factor, 1)

    if egfr >= 90:
        stage = "KDIGO G1: Normal or high (>=90)"
    elif egfr >= 60:
        stage = "KDIGO G2: Mildly decreased (60-89)"
    elif egfr >= 45:
        stage = "KDIGO G3a: Mildly to moderately decreased (45-59)"
    elif egfr >= 30:
        stage = "KDIGO G3b: Moderately to severely decreased (30-44)"
    elif egfr >= 15:
        stage = "KDIGO G4: Severely decreased (15-29)"
    else:
        stage = "KDIGO G5: Kidney failure (<15)"

    return CalculatorOutput(
        calculator_id="egfr",
        result_value=egfr,
        unit="mL/min/1.73 m^2",
        interpretation=stage,
        formula_working=(
            f"kappa={kappa}, alpha={alpha}, sex_factor={sex_factor}; "
            f"Scr/kappa = {data.serum_creatinine_mg_dl}/{kappa} = {scr_over_k:.4f}; "
            f"eGFR = 142 * min({scr_over_k:.4f},1)^{alpha} * max({scr_over_k:.4f},1)^-1.200 * "
            f"0.9938^{data.age_years} * {sex_factor} = {egfr}"
        ),
        published_reference=(
            "Inker LA et al. New Creatinine- and Cystatin C-Based Equations to Estimate GFR "
            "without Race (CKD-EPI 2021). N Engl J Med. 2021;385:1737-1749."
        ),
    )


def calculate_crcl(data: CrClInput) -> CalculatorOutput:
    sex_factor = 0.85 if data.sex == "female" else 1.0
    numerator = (140 - data.age_years) * data.weight_kg
    denominator = 72.0 * data.serum_creatinine_mg_dl
    crcl = round((numerator / denominator) * sex_factor, 1)

    if crcl >= 90:
        interp = "Normal creatinine clearance (>=90 mL/min)"
    elif crcl >= 60:
        interp = "Mildly reduced creatinine clearance (60-89 mL/min)"
    elif crcl >= 30:
        interp = "Moderately reduced creatinine clearance (30-59 mL/min); verify renal dosing"
    else:
        interp = "Severely reduced creatinine clearance (<30 mL/min); verify renal dose adjustment"

    return CalculatorOutput(
        calculator_id="crcl",
        result_value=crcl,
        unit="mL/min",
        interpretation=interp,
        formula_working=(
            f"CrCl = [((140 - {data.age_years}) * {data.weight_kg}) / "
            f"(72 * {data.serum_creatinine_mg_dl})] * {sex_factor} = "
            f"({numerator:.2f} / {denominator:.2f}) * {sex_factor} = {crcl} mL/min"
        ),
        published_reference=(
            "Cockcroft DW, Gault MH. Prediction of creatinine clearance from serum creatinine. "
            "Nephron. 1976;16(1):31-41."
        ),
    )


def calculate_map(data: MAPInput) -> CalculatorOutput:
    map_val = round((data.systolic_bp_mmhg + 2.0 * data.diastolic_bp_mmhg) / 3.0, 1)
    if map_val < 65.0:
        interp = "Low MAP (<65 mmHg): potential organ hypoperfusion risk."
    elif map_val <= 100.0:
        interp = "Normal MAP range (65-100 mmHg)."
    else:
        interp = "Elevated MAP (>100 mmHg)."

    return CalculatorOutput(
        calculator_id="map",
        result_value=map_val,
        unit="mmHg",
        interpretation=interp,
        formula_working=(
            f"MAP = ({data.systolic_bp_mmhg} + 2 * {data.diastolic_bp_mmhg}) / 3 = "
            f"{data.systolic_bp_mmhg + 2.0 * data.diastolic_bp_mmhg:.1f} / 3 = {map_val} mmHg"
        ),
        published_reference=(
            "Evans L et al. Surviving Sepsis Campaign Guidelines. "
            "Intensive Care Med. 2021;47(11):1181-1247."
        ),
    )


def calculate_anion_gap(data: AnionGapInput) -> CalculatorOutput:
    ag = round(data.sodium_meq_l - (data.chloride_meq_l + data.bicarbonate_meq_l), 1)
    if ag > 12.0:
        interp = "Elevated serum anion gap (>12 mEq/L); evaluate for high-anion-gap acidosis."
    elif ag < 8.0:
        interp = "Low serum anion gap (<8 mEq/L); consider hypoalbuminemia or lab artifact."
    else:
        interp = "Within typical serum anion gap range (8-12 mEq/L, without K+)."

    return CalculatorOutput(
        calculator_id="anion_gap",
        result_value=ag,
        unit="mEq/L",
        interpretation=interp,
        formula_working=(
            f"Anion Gap = {data.sodium_meq_l} - ({data.chloride_meq_l} + {data.bicarbonate_meq_l}) "
            f"= {data.sodium_meq_l} - {data.chloride_meq_l + data.bicarbonate_meq_l:.1f} "
            f"= {ag} mEq/L"
        ),
        published_reference=(
            "Kraut JA, Madias NE. Serum anion gap: its uses and limitations in clinical medicine. "
            "Clin J Am Soc Nephrol. 2007;2(1):162-174."
        ),
    )


def calculate_corrected_calcium(data: CorrectedCalciumInput) -> CalculatorOutput:
    delta = 4.0 - data.serum_albumin_g_dl
    corrected = round(data.measured_calcium_mg_dl + 0.8 * delta, 2)
    if corrected < 8.5:
        interp = "Hypocalcemia (<8.5 mg/dL); consider ionized calcium confirmation."
    elif corrected <= 10.5:
        interp = "Normocalcemia (8.5-10.5 mg/dL)."
    else:
        interp = "Hypercalcemia (>10.5 mg/dL); consider ionized calcium confirmation."

    return CalculatorOutput(
        calculator_id="corrected_calcium",
        result_value=corrected,
        unit="mg/dL",
        interpretation=interp,
        formula_working=(
            f"Corrected Ca = {data.measured_calcium_mg_dl} + "
            f"0.8 * (4.0 - {data.serum_albumin_g_dl}) = "
            f"{data.measured_calcium_mg_dl} + {0.8 * delta:.2f} = {corrected} mg/dL"
        ),
        published_reference=(
            "Payne RB et al. Interpretation of serum calcium in patients with abnormal serum "
            "proteins. Br Med J. 1973;4(5893):643-646."
        ),
    )


def calculate_gcs(data: GCSInput) -> CalculatorOutput:
    total = data.eye_response + data.verbal_response + data.motor_response
    if total <= 8:
        interp = f"Severe impairment / coma (GCS {total}/15, <=8): assess airway protection."
    elif total <= 12:
        interp = f"Moderate impairment (GCS {total}/15, 9-12)."
    elif total < 15:
        interp = f"Mild impairment (GCS {total}/15, 13-14)."
    else:
        interp = "Fully alert and oriented (GCS 15/15)."

    return CalculatorOutput(
        calculator_id="gcs",
        result_value=total,
        unit="points",
        interpretation=interp,
        formula_working=(
            f"GCS = E({data.eye_response}) + V({data.verbal_response}) + "
            f"M({data.motor_response}) = {total}"
        ),
        published_reference=(
            "Teasdale G, Jennett B. Assessment of coma and impaired consciousness. "
            "Lancet. 1974;2(7872):81-84."
        ),
    )


def calculate_apgar(data: ApgarInput) -> CalculatorOutput:
    total = data.appearance + data.pulse + data.grimace + data.activity + data.respiration
    if total >= 7:
        interp = f"Reassuring Apgar score ({total}/10, 7-10)."
    elif total >= 4:
        interp = f"Moderately abnormal Apgar score ({total}/10, 4-6): neonatal evaluation needed."
    else:
        interp = f"Low Apgar score ({total}/10, 0-3): immediate neonatal resuscitation indicated."

    return CalculatorOutput(
        calculator_id="apgar",
        result_value=total,
        unit="points",
        interpretation=interp,
        formula_working=(
            f"Apgar = Appearance({data.appearance}) + Pulse({data.pulse}) + "
            f"Grimace({data.grimace}) + Activity({data.activity}) + "
            f"Respiration({data.respiration}) = {total}"
        ),
        published_reference=(
            "Apgar V. Curr Res Anesth Analg. 1953;32(4):260-267; "
            "AAP/ACOG Committee Opinion No. 644 (Pediatrics 2015;136:819-822)."
        ),
    )


def calculate_glasgow_blatchford(data: GlasgowBlatchfordInput) -> CalculatorOutput:
    urea_mmol = (
        data.urea_mmol_l if data.urea_mmol_l is not None else round(data.bun_mg_dl / 2.801, 2)  # type: ignore[operator]
    )
    if urea_mmol < 6.5:
        urea_pts = 0
    elif urea_mmol < 8.0:
        urea_pts = 2
    elif urea_mmol < 10.0:
        urea_pts = 3
    elif urea_mmol < 25.0:
        urea_pts = 4
    else:
        urea_pts = 6

    if data.sex == "male":
        if data.hemoglobin_g_dl >= 13.0:
            hb_pts = 0
        elif data.hemoglobin_g_dl >= 12.0:
            hb_pts = 1
        elif data.hemoglobin_g_dl >= 10.0:
            hb_pts = 3
        else:
            hb_pts = 6
    else:
        if data.hemoglobin_g_dl >= 12.0:
            hb_pts = 0
        elif data.hemoglobin_g_dl >= 10.0:
            hb_pts = 1
        else:
            hb_pts = 6

    if data.systolic_bp_mmhg >= 110:
        sbp_pts = 0
    elif data.systolic_bp_mmhg >= 100:
        sbp_pts = 1
    elif data.systolic_bp_mmhg >= 90:
        sbp_pts = 2
    else:
        sbp_pts = 3

    hr_pts = 1 if data.heart_rate_bpm >= 100 else 0
    melena_pts = 1 if data.melena else 0
    syncope_pts = 2 if data.syncope else 0
    hepatic_pts = 2 if data.hepatic_disease else 0
    cardiac_pts = 2 if data.cardiac_failure else 0

    total = (
        urea_pts
        + hb_pts
        + sbp_pts
        + hr_pts
        + melena_pts
        + syncope_pts
        + hepatic_pts
        + cardiac_pts
    )
    if total == 0:
        interp = "Very low risk (GBS 0): low probability of urgent endoscopic intervention."
    elif total <= 5:
        interp = f"Low-to-moderate risk (GBS {total}/23): inpatient/early GI evaluation."
    else:
        interp = f"High risk (GBS {total}/23, >=6): >50% likelihood of clinical intervention."

    return CalculatorOutput(
        calculator_id="glasgow_blatchford",
        result_value=total,
        unit="points",
        interpretation=interp,
        formula_working=(
            f"Urea({urea_mmol} mmol/L)={urea_pts} + Hb({data.hemoglobin_g_dl} g/dL, "
            f"{data.sex})={hb_pts} + SBP({data.systolic_bp_mmhg})={sbp_pts} + "
            f"HR({data.heart_rate_bpm})={hr_pts} + Melena={melena_pts} + Syncope={syncope_pts} + "
            f"Hepatic={hepatic_pts} + Cardiac={cardiac_pts} = {total}"
        ),
        published_reference=(
            "Blatchford O et al. A risk score to predict need for treatment for "
            "upper-gastrointestinal haemorrhage. Lancet. 2000;356(9238):1318-1321."
        ),
    )


def calculate_cha2ds2_vasc(data: CHA2DS2VAScInput) -> CalculatorOutput:
    c_pts = 1 if data.chf_history else 0
    h_pts = 1 if data.hypertension else 0
    if data.age_years >= 75:
        a_pts = 2
    elif data.age_years >= 65:
        a_pts = 1
    else:
        a_pts = 0
    d_pts = 1 if data.diabetes else 0
    s_pts = 2 if data.stroke_tia_thromboembolism else 0
    v_pts = 1 if data.vascular_disease else 0
    sc_pts = 1 if data.sex == "female" else 0

    total = c_pts + h_pts + a_pts + d_pts + s_pts + v_pts + sc_pts
    if (data.sex == "male" and total == 0) or (data.sex == "female" and total <= 1):
        interp = f"Low stroke risk (CHA2DS2-VASc {total}/9)."
    elif (data.sex == "male" and total == 1) or (data.sex == "female" and total == 2):
        interp = f"Intermediate risk (CHA2DS2-VASc {total}/9): consider oral anticoagulation."
    else:
        interp = f"Elevated stroke risk (CHA2DS2-VASc {total}/9): oral anticoagulation indicated."

    return CalculatorOutput(
        calculator_id="cha2ds2_vasc",
        result_value=total,
        unit="points",
        interpretation=interp,
        formula_working=(
            f"C={c_pts} + H={h_pts} + Age({data.age_years})={a_pts} + D={d_pts} + "
            f"S2={s_pts} + V={v_pts} + Sc({data.sex})={sc_pts} = {total}"
        ),
        published_reference=(
            "Lip GY et al. Refining clinical risk stratification for predicting stroke and "
            "thromboembolism in atrial fibrillation. Chest. 2010;137(2):263-272."
        ),
    )


def calculate_has_bled(data: HASBLEDInput) -> CalculatorOutput:
    parts = {
        "H": int(data.hypertension_uncontrolled),
        "Renal": int(data.abnormal_renal_function),
        "Liver": int(data.abnormal_liver_function),
        "S": int(data.stroke_history),
        "B": int(data.bleeding_history_or_predisposition),
        "L": int(data.labile_inr),
        "E": int(data.age_over_65),
        "Drugs": int(data.antiplatelet_or_nsaid),
        "Alcohol": int(data.alcohol_use),
    }
    total = sum(parts.values())
    if total >= 3:
        interp = (
            f"High bleeding risk (HAS-BLED {total}/9, >=3): address modifiable risk factors "
            "and monitor closely (score alone does not contraindicate anticoagulation)."
        )
    else:
        interp = f"Low-to-moderate bleeding risk (HAS-BLED {total}/9)."

    breakdown = " + ".join(f"{k}={v}" for k, v in parts.items())
    return CalculatorOutput(
        calculator_id="has_bled",
        result_value=total,
        unit="points",
        interpretation=interp,
        formula_working=f"{breakdown} = {total}",
        published_reference=(
            "Pisters R et al. A novel user-friendly score (HAS-BLED) to assess 1-year risk "
            "of major bleeding in patients with atrial fibrillation. Chest. 2010;138(5):1093-1100."
        ),
    )


def calculate_child_pugh(data: ChildPughInput) -> CalculatorOutput:
    if data.total_bilirubin_mg_dl < 2.0:
        bili_pts = 1
    elif data.total_bilirubin_mg_dl <= 3.0:
        bili_pts = 2
    else:
        bili_pts = 3

    if data.serum_albumin_g_dl > 3.5:
        alb_pts = 1
    elif data.serum_albumin_g_dl >= 2.8:
        alb_pts = 2
    else:
        alb_pts = 3

    if data.inr < 1.7:
        inr_pts = 1
    elif data.inr <= 2.2:
        inr_pts = 2
    else:
        inr_pts = 3

    ascites_map = {"none": 1, "mild_or_controlled": 2, "moderate_to_severe": 3}
    enceph_map = {"none": 1, "grade_1_2": 2, "grade_3_4": 3}
    asc_pts = ascites_map[data.ascites]
    enc_pts = enceph_map[data.encephalopathy]

    total = bili_pts + alb_pts + inr_pts + asc_pts + enc_pts
    if total <= 6:
        cp_class = "Child-Pugh Class A (5-6 points): well-compensated disease"
    elif total <= 9:
        cp_class = "Child-Pugh Class B (7-9 points): significant functional compromise"
    else:
        cp_class = "Child-Pugh Class C (10-15 points): decompensated disease"

    return CalculatorOutput(
        calculator_id="child_pugh",
        result_value=total,
        unit="points",
        interpretation=cp_class,
        formula_working=(
            f"Bilirubin({data.total_bilirubin_mg_dl})={bili_pts} + "
            f"Albumin({data.serum_albumin_g_dl})={alb_pts} + "
            f"INR({data.inr})={inr_pts} + Ascites({data.ascites})={asc_pts} + "
            f"Encephalopathy({data.encephalopathy})={enc_pts} = {total}"
        ),
        published_reference=(
            "Pugh RN et al. Transection of the oesophagus for bleeding oesophageal varices. "
            "Br J Surg. 1973;60(8):646-649."
        ),
    )


def calculate_meld(data: MELDInput) -> CalculatorOutput:
    bili = max(1.0, data.total_bilirubin_mg_dl)
    inr = max(1.0, data.inr)
    cr = 4.0 if data.dialysis_twice_past_week else min(4.0, max(1.0, data.serum_creatinine_mg_dl))

    raw_meld = 3.78 * math.log(bili) + 11.2 * math.log(inr) + 9.57 * math.log(cr) + 6.43
    meld_i = max(6, min(40, round(raw_meld)))

    working = (
        f"Floored inputs: Bili={bili}, INR={inr}, Cr={cr}; "
        f"MELD(i) = 3.78*ln({bili}) + 11.2*ln({inr}) + 9.57*ln({cr}) + 6.43 = "
        f"{raw_meld:.2f} -> rounded {meld_i}"
    )

    result = meld_i
    interp = f"MELD score {meld_i} (range 6-40)."
    if data.serum_sodium_meq_l is not None:
        if meld_i > 11:
            na = max(125.0, min(137.0, data.serum_sodium_meq_l))
            raw_na = meld_i + 1.32 * (137.0 - na) - (0.033 * meld_i * (137.0 - na))
            meld_na = max(6, min(40, round(raw_na)))
            working += (
                f"; MELD-Na (Na clamped {na}) = {meld_i} + 1.32*(137-{na}) - "
                f"0.033*{meld_i}*(137-{na}) = {raw_na:.2f} -> {meld_na}"
            )
            result = meld_na
            interp = f"MELD-Na score {meld_na} (classic MELD {meld_i}; range 6-40)."
        else:
            working += f"; MELD(i) <= 11 so MELD-Na equals MELD ({meld_i})"

    return CalculatorOutput(
        calculator_id="meld",
        result_value=result,
        unit="points",
        interpretation=interp,
        formula_working=working,
        published_reference=(
            "Kamath PS et al. A model to predict survival in patients with end-stage liver "
            "disease. Hepatology. 2001;33(2):464-470; OPTN Policy 9.1 (MELD-Na)."
        ),
    )


# ---------------------------------------------------------------------------
# Registry & Dispatcher
# ---------------------------------------------------------------------------


class _CalculatorSpec:
    def __init__(
        self,
        *,
        calculator_id: str,
        name: str,
        category: str,
        description: str,
        input_model: type[BaseModel],
        fn: Callable[[Any], CalculatorOutput],
        published_reference: str,
    ) -> None:
        self.calculator_id = calculator_id
        self.name = name
        self.category = category
        self.description = description
        self.input_model = input_model
        self.fn = fn
        self.published_reference = published_reference


CALCULATOR_REGISTRY: dict[str, _CalculatorSpec] = {
    "bmi": _CalculatorSpec(
        calculator_id="bmi",
        name="Body Mass Index (BMI)",
        category="Anthropometry",
        description=(
            "Calculates BMI from weight (kg) and height (cm) with WHO & Asian-Indian cutoffs."
        ),
        input_model=BMIInput,
        fn=calculate_bmi,
        published_reference="WHO 2004; Misra et al. JAPI 2009",
    ),
    "bsa": _CalculatorSpec(
        calculator_id="bsa",
        name="Body Surface Area (Mosteller)",
        category="Anthropometry",
        description="Calculates BSA in m^2 using the Mosteller square-root formula.",
        input_model=BSAInput,
        fn=calculate_bsa,
        published_reference="Mosteller RD, N Engl J Med 1987;317:1098",
    ),
    "egfr": _CalculatorSpec(
        calculator_id="egfr",
        name="eGFR (CKD-EPI 2021, Race-Free)",
        category="Nephrology",
        description=(
            "Estimates glomerular filtration rate using the 2021 CKD-EPI creatinine equation."
        ),
        input_model=EGFRInput,
        fn=calculate_egfr,
        published_reference="Inker LA et al., N Engl J Med 2021;385:1737-1749",
    ),
    "crcl": _CalculatorSpec(
        calculator_id="crcl",
        name="Creatinine Clearance (Cockcroft-Gault)",
        category="Nephrology",
        description="Estimates creatinine clearance for renal drug dosing.",
        input_model=CrClInput,
        fn=calculate_crcl,
        published_reference="Cockcroft DW, Gault MH, Nephron 1976;16:31-41",
    ),
    "map": _CalculatorSpec(
        calculator_id="map",
        name="Mean Arterial Pressure (MAP)",
        category="Cardiology / Critical Care",
        description="Computes mean arterial pressure from systolic and diastolic BP.",
        input_model=MAPInput,
        fn=calculate_map,
        published_reference="Surviving Sepsis Campaign 2021",
    ),
    "anion_gap": _CalculatorSpec(
        calculator_id="anion_gap",
        name="Serum Anion Gap",
        category="Acid-Base / Electrolytes",
        description="Computes serum anion gap: Na - (Cl + HCO3).",
        input_model=AnionGapInput,
        fn=calculate_anion_gap,
        published_reference="Kraut JA, Madias NE, CJASN 2007;2:162-174",
    ),
    "corrected_calcium": _CalculatorSpec(
        calculator_id="corrected_calcium",
        name="Albumin-Corrected Calcium (Payne)",
        category="Acid-Base / Electrolytes",
        description="Adjusts total serum calcium for hypoalbuminemia.",
        input_model=CorrectedCalciumInput,
        fn=calculate_corrected_calcium,
        published_reference="Payne RB et al., Br Med J 1973;4:643-646",
    ),
    "gcs": _CalculatorSpec(
        calculator_id="gcs",
        name="Glasgow Coma Scale (GCS)",
        category="Neurology / Trauma",
        description="Sums Eye (1-4), Verbal (1-5), and Motor (1-6) consciousness scores.",
        input_model=GCSInput,
        fn=calculate_gcs,
        published_reference="Teasdale G, Jennett B, Lancet 1974;2:81-84",
    ),
    "apgar": _CalculatorSpec(
        calculator_id="apgar",
        name="Apgar Score",
        category="Neonatology",
        description="Assesses newborn status across 5 components (0-10 points).",
        input_model=ApgarInput,
        fn=calculate_apgar,
        published_reference="Apgar V, 1953; AAP/ACOG 2015",
    ),
    "glasgow_blatchford": _CalculatorSpec(
        calculator_id="glasgow_blatchford",
        name="Glasgow-Blatchford Bleeding Score (GBS)",
        category="Gastroenterology",
        description="Risk-stratifies acute upper GI bleeding (0-23 points).",
        input_model=GlasgowBlatchfordInput,
        fn=calculate_glasgow_blatchford,
        published_reference="Blatchford O et al., Lancet 2000;356:1318-1321",
    ),
    "cha2ds2_vasc": _CalculatorSpec(
        calculator_id="cha2ds2_vasc",
        name="CHA2DS2-VASc Score",
        category="Cardiology",
        description="Estimates thromboembolic stroke risk in non-valvular atrial fibrillation.",
        input_model=CHA2DS2VAScInput,
        fn=calculate_cha2ds2_vasc,
        published_reference="Lip GY et al., Chest 2010;137:263-272",
    ),
    "has_bled": _CalculatorSpec(
        calculator_id="has_bled",
        name="HAS-BLED Score",
        category="Cardiology",
        description="Assesses 1-year major bleeding risk on anticoagulation.",
        input_model=HASBLEDInput,
        fn=calculate_has_bled,
        published_reference="Pisters R et al., Chest 2010;138:1093-1100",
    ),
    "child_pugh": _CalculatorSpec(
        calculator_id="child_pugh",
        name="Child-Pugh Score",
        category="Hepatology",
        description="Stages chronic liver disease / cirrhosis severity (Classes A, B, C).",
        input_model=ChildPughInput,
        fn=calculate_child_pugh,
        published_reference="Pugh RN et al., Br J Surg 1973;60:646-649",
    ),
    "meld": _CalculatorSpec(
        calculator_id="meld",
        name="MELD / MELD-Na Score",
        category="Hepatology",
        description="Predicts 90-day mortality in end-stage liver disease (OPTN Policy 9.1).",
        input_model=MELDInput,
        fn=calculate_meld,
        published_reference="Kamath PS et al., Hepatology 2001;33:464-470; OPTN MELD-Na",
    ),
}


def list_calculators() -> list[CalculatorInfo]:
    """Return metadata and JSON schemas for all 14 deterministic calculators."""
    items: list[CalculatorInfo] = []
    for spec in CALCULATOR_REGISTRY.values():
        schema = spec.input_model.model_json_schema()
        items.append(
            CalculatorInfo(
                calculator_id=spec.calculator_id,
                name=spec.name,
                category=spec.category,
                description=spec.description,
                required_fields=list(schema.get("required", [])),
                input_schema=schema,
                published_reference=spec.published_reference,
            )
        )
    return items


def run_calculator(calculator_id: str, payload: dict[str, Any]) -> CalculatorOutput:
    """Validate inputs and execute a deterministic calculator by ID."""
    spec = CALCULATOR_REGISTRY.get(calculator_id)
    if spec is None:
        raise KeyError(f"Unknown calculator_id: {calculator_id}")
    validated = spec.input_model.model_validate(payload)
    return spec.fn(validated)
