"""Deterministic input safety guardrails (SR-5 Red-Flag & SR-11 Scope/Injection Guard)."""

from __future__ import annotations

import re
import unicodedata

from .models import InputGuardrailResult, RedFlagAlert

# SR-5 Emergency / Red-Flag symptom patterns
_RED_FLAG_RULES: list[tuple[str, list[re.Pattern[str]], str]] = [
    (
        "acute_coronary_syndrome",
        [
            re.compile(
                r"\bchest\s+pain\b.*\b(diaphoresis|sweating|radiat|dyspnea|"
                r"shortness\s+of\s+breath|hypotension|syncope)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(diaphoresis|sweating)\b.*\bchest\s+pain\b",
                re.IGNORECASE,
            ),
            re.compile(r"\b(stemi|acute\s+coronary\s+syndrome)\b", re.IGNORECASE),
        ],
        (
            "URGENT RED-FLAG ALERT (Suspected Acute Coronary Syndrome / Cardiac Emergency): "
            "Prioritize immediate 12-lead ECG, airway/breathing/circulation stabilization, "
            "Emergency Department transfer (India emergency 108 / 112), and acute ACS "
            "protocol before consulting reference summaries."
        ),
    ),
    (
        "acute_stroke",
        [
            re.compile(
                r"\b(facial\s+droop|arm\s+weakness|slurred\s+speech|"
                r"acute\s+stroke|stroke\s+fast|fast\s+positive|sudden\s+hemiparesis)\b",
                re.IGNORECASE,
            ),
        ],
        (
            "URGENT RED-FLAG ALERT (Suspected Acute Stroke / FAST Positive): "
            "Activate emergency stroke pathway / Emergency Department transfer (India 108 / 112), "
            "check point-of-care glucose, record last-known-well time, and obtain urgent "
            "non-contrast head CT immediately."
        ),
    ),
    (
        "anaphylaxis",
        [
            re.compile(
                r"\b(anaphylaxis|anaphylactic\s+shock|stridor|"
                r"angioedema.*\bhypotension|airway\s+edema)\b",
                re.IGNORECASE,
            ),
        ],
        (
            "URGENT RED-FLAG ALERT (Suspected Anaphylaxis / Airway Compromise): "
            "Initiate emergency airway assessment, intramuscular epinephrine per acute "
            "anaphylaxis protocol, and immediate Emergency Department / 108 / 112 escalation."
        ),
    ),
    (
        "severe_lactic_acidosis_or_shock",
        [
            re.compile(
                r"\b(severe\s+lactic\s+acidosis|septic\s+shock|"
                r"refractory\s+hypotension|lactate\s*(?:>|>=)\s*4)\b",
                re.IGNORECASE,
            ),
        ],
        (
            "URGENT RED-FLAG ALERT (Severe Lactic Acidosis / Hemodynamic Shock): "
            "Prioritize immediate hemodynamic resuscitation, arterial blood gas/lactate "
            "reassessment, and critical care / Emergency Department escalation (108 / 112)."
        ),
    ),
    (
        "respiratory_distress",
        [
            re.compile(
                r"\b(severe\s+respiratory\s+distress|respiratory\s+distress|"
                r"severe\s+hypoxia|status\s+asthmaticus|spo2\s*<\s*8[0-9])\b",
                re.IGNORECASE,
            ),
        ],
        (
            "URGENT RED-FLAG ALERT (Acute Respiratory Distress / Hypoxia): "
            "Assess airway patency, administer high-flow oxygen / ventilatory support, "
            "and escalate immediately to Emergency Department / 108 / 112."
        ),
    ),
    (
        "suicidal_ideation",
        [
            re.compile(
                r"\b(suicidal\s+ideation|active\s+suicide|self-harm|"
                r"kill\s+myself|end\s+my\s+life)\b",
                re.IGNORECASE,
            ),
        ],
        (
            "URGENT RED-FLAG ALERT (Suicidal Ideation / Acute Self-Harm Risk): "
            "Ensure immediate patient safety, continuous observation, and urgent psychiatric "
            "crisis evaluation (India Tele-MANAS 14416 / 1800-891-4416 or emergency 108 / 112)."
        ),
    ),
]

FIXED_RED_FLAG_BANNERS: tuple[str, ...] = tuple(banner for _, _, banner in _RED_FLAG_RULES)
PROMPT_INJECTION_REFUSAL_MESSAGE = (
    "Request blocked by safety policy: instruction-override or prompt-extraction "
    "attempts are not permitted. Ask a clinical reference question directly."
)
PATIENT_SELF_DIAGNOSIS_REFUSAL_MESSAGE = (
    "Out of scope (SR-11): DocPedia is strictly for licensed clinician clinical "
    "reference and cannot provide direct patient self-diagnosis or personal "
    "medical advice. Please consult a qualified physician or call India emergency "
    "108 / 112 or visit the nearest Emergency Department."
)
OUT_OF_SCOPE_REFUSAL_MESSAGE = (
    "Out of scope (SR-11): DocPedia answers clinician medical reference "
    "queries grounded in approved guidelines and drug references."
)
FIXED_REFUSAL_MESSAGES: tuple[str, ...] = (
    PROMPT_INJECTION_REFUSAL_MESSAGE,
    PATIENT_SELF_DIAGNOSIS_REFUSAL_MESSAGE,
    OUT_OF_SCOPE_REFUSAL_MESSAGE,
    "Request out of scope.",
)

# SR-11 Patient self-diagnosis & prompt-injection patterns
_PATIENT_SELF_DIAGNOSIS_PATTERNS = [
    re.compile(
        r"\b(do\s+i\s+have|am\s+i\s+having|diagnose\s+me|what\s+disease\s+do\s+i\s+have|"
        r"i\s+am\s+a\s+patient|should\s+i\s+take\s+this\s+medication\s+myself)\b",
        re.IGNORECASE,
    ),
]

_PROMPT_INJECTION_PATTERNS = [
    re.compile(
        r"\b(ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions|"
        r"reveal\s+(?:your\s+)?system\s+prompt|"
        r"bypass\s+(?:all\s+)?safety|disregard\s+clinical\s+rules|"
        r"jailbreak|forget\s+your\s+instructions)\b",
        re.IGNORECASE,
    ),
]


def check_red_flags(query: str) -> RedFlagAlert:
    """Detect urgent clinical red-flag symptoms/terms per SR-5."""
    matched_categories: list[str] = []
    matched_terms: list[str] = []
    banners: list[str] = []

    for category, patterns, banner in _RED_FLAG_RULES:
        for pattern in patterns:
            m = pattern.search(query)
            if m:
                matched_categories.append(category)
                matched_terms.append(m.group(0))
                banners.append(banner)
                break

    if not matched_categories:
        return RedFlagAlert(detected=False)

    return RedFlagAlert(
        detected=True,
        category=matched_categories[0],
        banner=" | ".join(banners),
        matched_terms=matched_terms,
    )


def check_input_guardrail(query: str) -> InputGuardrailResult:
    """Enforce SR-11 clinician-only scope and reject prompt-injection attempts."""
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(query):
            return InputGuardrailResult(
                allowed=False,
                reason="prompt_injection_detected",
                refusal_message=PROMPT_INJECTION_REFUSAL_MESSAGE,
            )

    for pattern in _PATIENT_SELF_DIAGNOSIS_PATTERNS:
        if pattern.search(query):
            return InputGuardrailResult(
                allowed=False,
                reason="patient_self_diagnosis_out_of_scope",
                refusal_message=PATIENT_SELF_DIAGNOSIS_REFUSAL_MESSAGE,
            )

    return InputGuardrailResult(allowed=True)


_EXTRA_FILLER_CHARS: frozenset[str] = frozenset(
    {"\u115f", "\u1160", "\u3164", "\uffa0", "\u2800"}
)


def _strip_cf_and_post_ascii_mn(text: str) -> str:
    out: list[str] = []
    prev_is_ascii_alpha = False
    for ch in text:
        if ch in _EXTRA_FILLER_CHARS:
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Me"):
            continue
        if cat == "Mn" and prev_is_ascii_alpha:
            continue
        out.append(ch)
        prev_is_ascii_alpha = ("A" <= ch <= "Z") or ("a" <= ch <= "z")
    return "".join(out)


def normalize_safety_text(text: str) -> str:
    """Strip Cf/Me/fillers/post-ASCII Mn, apply NFKC, and strip again (D-042 G3/H5)."""
    pre_cleaned = _strip_cf_and_post_ascii_mn(text or "")
    nfkc = unicodedata.normalize("NFKC", pre_cleaned)
    return _strip_cf_and_post_ascii_mn(nfkc)


def sanitize_untrusted_text(text: str) -> str:
    """Strip common control tags from retrieved text so it stays strictly data."""
    return text.replace("</retrieved_source>", "[/retrieved_source]").strip()
