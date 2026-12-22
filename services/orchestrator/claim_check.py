"""Deterministic claim verification against cited passages (D-082..D-093).

Checks:
1. Numeric & token-family fidelity:
   - Unescapes HTML entities, strips markdown links/images keeping their text,
     removes markdown emphasis/escape chars, joins digit groups across
     U+2009/U+202F/U+00A0 before NFKC, collapses whitespace runs to one space.
   - Detects Unicode category `Nl` glyphs (e.g. Ⅻ) before NFKC and unparsed
     Unicode numeric glyphs (e.g. 五十, ፭) on sentences via `"UNPARSED"`.
   - On sentence side, ordinary-space digit groups (`\\d{1,3} \\d{3}`) also
     require the joined value (e.g. `"2 500"` -> requires `"2500"`).
   - Verifies D-087 token families (`diabetes_type`, `cyp`, `vitamin_b`,
     `vitamin_d`, `brca`, `glp`) via conflict rule (`token_conflict`) and
     erases all family/non-family allow-listed tokens before number extraction.
2. Compound unit pairs (D-086/D-088..D-093): `(value, base_unit, denominators)`
   must match in the cited passage(s) (`unit_mismatch`), including range start
   values (`A-B unit`, `A to B unit`, `A or B unit`, `between A and B unit`),
   `/dose`/`per dose` skipped while continuing the chain, time denominators
   (`day`/`h`/`min` optional when one-sided; `week`/`month`/`?<word>` strict),
   `/<unk>` fail-closed on both sides and `per <unk>` sentence-only, plus
   trailing time hints anchored immediately after a dose unit/denom chain.
3. Patient-directed wording (D-082/D-085): removes `patient_phrase_exceptions.json`
   before matching `patient_directed_phrases.json`.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from importlib import resources
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import CitationMetadata

logger = logging.getLogger(__name__)

# Env switches read once at import time; ONLY exact trimmed "false" disables.
CLAIM_CHECK_NUMBERS: bool = os.getenv("CLAIM_CHECK_NUMBERS", "").strip() != "false"
CLAIM_CHECK_PATIENT_WORDING: bool = (
    os.getenv("CLAIM_CHECK_PATIENT_WORDING", "").strip() != "false"
)
CLAIM_CHECK_UNIT_PAIRS: bool = os.getenv("CLAIM_CHECK_UNIT_PAIRS", "").strip() != "false"

_DATA_PACKAGE = "orchestrator.claim_data"

_NON_QUANTITY_PHRASES: tuple[str, ...] = ()
_FREQUENCY_PHRASES: list[tuple[str, str]] = []
_PATIENT_DIRECTED_PHRASES: tuple[str, ...] = ()
_PATIENT_EXCEPTION_PHRASES: tuple[str, ...] = ()
_DOSE_UNIT_PAIRS: list[tuple[str, str]] = []
_TOKEN_FAMILY_SYN_PAIRS: list[tuple[str, str, str]] = []
_DATA_LOAD_ERROR: bool = False

_NON_QUANTITY_RE: re.Pattern[str] | None = None
_FREQUENCY_RE: re.Pattern[str] | None = None
_FREQUENCY_LOOKUP: dict[str, str] = {}
_PATIENT_DIRECTED_RE: re.Pattern[str] | None = None
_PATIENT_EXCEPTION_RE: re.Pattern[str] | None = None
_DOSE_UNIT_LOOKUP: dict[str, str] = {}
_DOSE_UNIT_RE: re.Pattern[str] | None = None
_UNIT_SCAN_TOKEN_RE: re.Pattern[str] | None = None
_UNIT_24H_RE: re.Pattern[str] | None = None
_TOKEN_FAMILY_LOOKUP: dict[str, tuple[str, str]] = {}
_TOKEN_FAMILY_RE: re.Pattern[str] | None = None

_CYP_SPACE_NORM_RE = re.compile(
    r"\bcyp[\s-]*(\d{1,2})[\s-]*([a-z])(\d{0,2})\b",
    re.IGNORECASE,
)
_VITAMIN_SPACE_NORM_RE = re.compile(
    r"\bvitamin[\s-]+([a-z])[\s-]+(\d{1,2})\b",
    re.IGNORECASE,
)
_LETTER_DIGIT_ID_NORM_RE = re.compile(
    r"\b(brca|sglt|dpp|her|cd|fev|pao|paco|spo|fio|hba|p2y)[\s-]+(\d+[a-z]?)\b",
    re.IGNORECASE,
)
_GLP_RA_NORM_RE = re.compile(r"\bglp[\s-]*([12])(?:\s*ra)?\b", re.IGNORECASE)
_CYP_TOKEN_RE = re.compile(
    r"(?<![a-z0-9-])(cyp\d{1,2}[a-z]\d{0,2})s?(?![a-z0-9-])",
    re.IGNORECASE,
)

_MD_LINK_OR_IMG_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_STRIP_TRANS = str.maketrans("", "", "*_`~\\")
_VULGAR_FRACTION_CHARS = "\u00BC-\u00BE\u2150-\u215E"
_DIGIT_BEFORE_VULGAR_RE = re.compile(rf"(\d)([{_VULGAR_FRACTION_CHARS}])")
_SPECIAL_SPACE_GROUPED_RE = re.compile(
    r"\b\d{1,3}(?:[\u00a0\u2009\u202f]\d{3})+(?:\.\d+)?\b"
)
_ORDINARY_SPACE_GROUPED_RE = re.compile(r"(?<!\d)\d{1,3}(?: \d{3})+(?!\d)")
_CARET_UNIT_EXPONENT_RE = re.compile(r"\b(m|cm|mm)\s*\^\s*([23])\b", re.IGNORECASE)
_COMMA_GROUPED_NUMBER_RE = re.compile(r"\b\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?\b")
_MIXED_FRACTION_RE = re.compile(
    r"(?<![a-z0-9/.])\b(\d+)\s+(\d{1,2})/(\d{1,2})(?![a-z0-9/.])"
)
_STANDALONE_FRACTION_RE = re.compile(
    r"(?<![a-z0-9/.])(\d{1,2})/(\d{1,2})(?![a-z0-9/.])"
)
_FRACTIONAL_WORDS_RE = re.compile(
    r"\b(a|an|one)\s+(half|quarter)\b",
    re.IGNORECASE,
)

_ALLOWLIST_DIABETES_RE = re.compile(
    r"\btype[\s-]+(?:[12]|i{1,2})[\s-]+(?:diabetes(?:\s+mellitus)?|diabetics?|dm)\b",
    re.IGNORECASE,
)
_ALLOWLIST_VITAMIN_PHRASE_RE = re.compile(
    r"\bvitamin\s+(?:b12|d3)\b",
    re.IGNORECASE,
)
_EXPLICIT_ALLOWLIST_TOKENS_RE = re.compile(
    r"(?<![a-z0-9-])"
    r"(?:"
    r"sglt2i?"
    r"|dpp-4i?"
    r"|dpp4"
    r"|glp-1(?:ra)?"
    r"|hba1c"
    r"|spo2"
    r"|pao2"
    r"|paco2"
    r"|fio2"
    r"|fev1"
    r"|cha2ds2-vasc"
    r"|covid-19"
    r"|sars-cov-2"
    r"|t[12]dm"
    r"|p2y12"
    r"|il-6"
    r"|cd4"
    r"|her2"
    r"|brca[12]"
    r"|cyp\d{1,2}[a-z]\d{0,2}"
    r")s?"
    r"(?![a-z0-9-])",
    re.IGNORECASE,
)

_NON_TIME_DENOM_ALIASES: dict[str, str] = {
    "kg body weight": "kg",
    "kg of body weight": "kg",
    "kg bw": "kg",
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "m2": "m2",
    "m^2": "m2",
    "sq m": "m2",
    "square metre": "m2",
    "square metres": "m2",
    "square meter": "m2",
    "square meters": "m2",
    "ml": "mL",
    "mls": "mL",
    "millilitre": "mL",
    "millilitres": "mL",
    "milliliter": "mL",
    "milliliters": "mL",
    "cc": "mL",
    "l": "L",
    "litre": "L",
    "litres": "L",
    "liter": "L",
    "liters": "L",
}
_TIME_DENOM_MAP: dict[str, str] = {
    "day": "day",
    "days": "day",
    "d": "day",
    "24 hours": "day",
    "24 h": "day",
    "24h": "day",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "week": "week",
    "weeks": "week",
    "wk": "week",
    "wks": "week",
    "month": "month",
    "months": "month",
    "mo": "month",
}
_TIME_SLASH_ALT = (
    r"24[ \t]*hours|24[ \t]*h|days?|d|hours?|hrs?|h|minutes?|mins?|min|weeks?|wks?|months?|mo"
)
_NON_TIME_ALT = "|".join(
    re.escape(k) for k in sorted(_NON_TIME_DENOM_ALIASES.keys(), key=len, reverse=True)
)
_IGNORED_DOSE_DENOM_RE = re.compile(
    r"[ \t]*(?:/[ \t]*|[ \t]+\bper\b[ \t-]+)dose(?![a-z0-9])",
    re.IGNORECASE,
)
_SLASH_DENOM_STEP_RE = re.compile(
    rf"[ \t]*/[ \t]*({_NON_TIME_ALT}|{_TIME_SLASH_ALT})(?![a-z0-9])",
    re.IGNORECASE,
)
_PREP_DENOM_STEP_RE = re.compile(
    rf"[ \t]+(?:\bper\b[ \t-]+({_NON_TIME_ALT}|{_TIME_SLASH_ALT})"
    r"|(?:over|in)[ \t]+(24[ \t]+hours))(?![a-z0-9])",
    re.IGNORECASE,
)
_UNKNOWN_SLASH_DENOM_STEP_RE = re.compile(
    r"[ \t]*/[ \t]*([a-z][a-z0-9]*)",
    re.IGNORECASE,
)
_UNKNOWN_PER_DENOM_STEP_RE = re.compile(
    r"[ \t]+\bper\b[ \t-]+([a-z][a-z0-9]*)",
    re.IGNORECASE,
)
_TRAILING_TIME_HINT_RE = re.compile(
    r"[ \t]*(?:"
    r"(?P<week>(?:once[ \t]+(?:weekly|a[ \t]+week)|every[ \t]+week|per[ \t]+week|weekly))"
    r"|(?P<month>(?:once[ \t]+(?:monthly|a[ \t]+month)|every[ \t]+month|per[ \t]+month|monthly))"
    r"|(?P<day>(?:daily|a[ \t]+day|every[ \t]+day|each[ \t]+day))"
    r"|(?P<h>(?:hourly|every[ \t]+hour|an[ \t]+hour))"
    r"|(?P<min>(?:a[ \t]+minute|every[ \t]+minute))"
    r")(?![a-z0-9-])",
    re.IGNORECASE,
)
_ONCE_WEEK_MONTH_RE = re.compile(
    r"(?<![a-z0-9])once\s+(?:(weekly|a\s+week)|(monthly|a\s+month))(?![a-z0-9])",
    re.IGNORECASE,
)
_SENTENCE_PART_SPLIT_RE = re.compile(
    r"(?<=[!?])\s+|\n+|(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bapprox)\.\s+",
    re.IGNORECASE,
)

_UNIT_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_TEEN_WORDS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SMALL_OR_TENS_WORDS: dict[str, int] = {**_UNIT_WORDS, **_TEEN_WORDS, **_TENS_WORDS}
_SCALE_WORDS: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "lakh": 100000,
    "million": 1000000,
    "crore": 10000000,
    "billion": 1000000000,
}
_STANDALONE_QUANTITY_WORDS: dict[str, str] = {
    "half": "0.5",
    "quarter": "0.25",
    "once": "1",
    "twice": "2",
    "thrice": "3",
    "dozen": "12",
}
_FRAC_NUM_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
}
_FRAC_DEN_WORDS: dict[str, int] = {
    "half": 2,
    "quarter": 4,
}

# Tokenizer preserves hyphen / whitespace vs other punctuation delimiters so
# compound number words ("twenty-five") combine while ranges ("5-10") split.
_SCAN_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)+|\d+(?:\.\d+)?|\.\d+|[a-z]+(?:-[a-z]+)?|-|\s+|[^\s\da-z-]+",
    re.IGNORECASE,
)


def _strip_format_chars(text: str) -> str:
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _remove_special_spaces(match: re.Match[str]) -> str:
    return (
        match.group(0)
        .replace("\u00a0", "")
        .replace("\u2009", "")
        .replace("\u202f", "")
    )


def _has_raw_nl_category(text: str) -> bool:
    return any(unicodedata.category(ch) == "Nl" for ch in text)


def _normalize_common(text: str, *, join_special_spaces: bool = False) -> str:
    """Unescape entities, strip md links & emphasis, join special spaces, NFKC, collapse ws."""
    unescaped = html.unescape(text)
    unescaped = _MD_LINK_OR_IMG_RE.sub(r"\1", unescaped)
    unescaped = unescaped.translate(_MD_STRIP_TRANS)
    if join_special_spaces:
        unescaped = _SPECIAL_SPACE_GROUPED_RE.sub(_remove_special_spaces, unescaped)
    spaced = _DIGIT_BEFORE_VULGAR_RE.sub(r"\1 \2", unescaped)
    nfkc = unicodedata.normalize("NFKC", spaced)
    cleaned = _strip_format_chars(nfkc)
    cleaned = (
        cleaned.replace("\u2044", "/")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def _normalize_key(phrase: str) -> str:
    return re.sub(r"[\s-]+", " ", _normalize_common(phrase.strip())).strip()


def _validate_string_list_payload(data: Any) -> tuple[str, ...]:
    if not isinstance(data, dict):
        raise ValueError("invalid_schema")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError("invalid_version")
    items = data.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("invalid_items")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("invalid_item_entry")
        norm = _normalize_common(item.strip()).strip()
        if not norm:
            raise ValueError("invalid_empty_normalized_entry")
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


def _validate_group_mapping_payload(data: Any) -> list[tuple[str, str]]:
    if not isinstance(data, dict):
        raise ValueError("invalid_schema")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError("invalid_version")
    groups = data.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("invalid_groups")
    pairs: list[tuple[str, str]] = []
    seen_across: dict[str, str] = {}
    for code, phrases in groups.items():
        if not isinstance(code, str) or not code.strip():
            raise ValueError("invalid_group_key")
        if not isinstance(phrases, list) or not phrases:
            raise ValueError("invalid_group_phrases")
        canonical = code.strip()
        for phrase in phrases:
            if not isinstance(phrase, str) or not phrase.strip():
                raise ValueError("invalid_phrase_entry")
            norm = _normalize_common(phrase.strip()).strip()
            if not norm:
                raise ValueError("invalid_empty_normalized_entry")
            existing = seen_across.get(norm)
            if existing is not None and existing != canonical:
                raise ValueError("duplicate_group_entry")
            seen_across[norm] = canonical
            pairs.append((norm, canonical))
    return pairs


def _validate_token_families_payload(data: Any) -> list[tuple[str, str, str]]:
    if not isinstance(data, dict):
        raise ValueError("invalid_schema")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError("invalid_version")
    families = data.get("families")
    if not isinstance(families, dict) or not families:
        raise ValueError("invalid_families")
    entries: list[tuple[str, str, str]] = []
    seen_across: dict[str, str] = {}
    for fam_name, members in families.items():
        if not isinstance(fam_name, str) or not fam_name.strip():
            raise ValueError("invalid_family_name")
        if not isinstance(members, list) or not members:
            raise ValueError("invalid_family_members")
        fam_clean = fam_name.strip().lower()
        for member_idx, synonyms in enumerate(members):
            if not isinstance(synonyms, list) or not synonyms:
                raise ValueError("invalid_member_synonyms")
            member_id = f"{fam_clean}:{member_idx}"
            for syn in synonyms:
                if not isinstance(syn, str) or not syn.strip():
                    raise ValueError("invalid_synonym")
                norm_raw = _normalize_common(syn.strip()).strip()
                norm_key = _normalize_key(syn)
                if not norm_raw or not norm_key:
                    raise ValueError("invalid_empty_normalized_entry")
                existing = seen_across.get(norm_key)
                if existing is not None and existing != member_id:
                    raise ValueError("duplicate_family_synonym")
                seen_across[norm_key] = member_id
                entries.append((norm_raw, fam_clean, member_id))
    return entries


def _build_phrase_boundary_regex(
    phrases: list[str] | tuple[str, ...],
    *,
    flexible_hyphen_space: bool = False,
) -> re.Pattern[str]:
    ordered = sorted(set(phrases), key=len, reverse=True)
    parts: list[str] = []
    for p in ordered:
        if flexible_hyphen_space:
            segs = [re.escape(seg) for seg in re.split(r"[\s-]+", p) if seg]
            parts.append(r"[\s-]+".join(segs))
        else:
            parts.append(re.escape(p))
    alternation = "|".join(parts)
    return re.compile(rf"(?<![a-z0-9])(?:{alternation})(?![a-z0-9])", re.IGNORECASE)


def _read_claim_json(filename: str) -> Any:
    try:
        file_ref = resources.files(_DATA_PACKAGE).joinpath(filename)
        raw = file_ref.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValueError("file_not_found") from exc
    except OSError as exc:
        raise ValueError("io_error") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid_json") from exc


def _load_claim_data() -> None:
    global _NON_QUANTITY_PHRASES
    global _FREQUENCY_PHRASES
    global _PATIENT_DIRECTED_PHRASES
    global _PATIENT_EXCEPTION_PHRASES
    global _DOSE_UNIT_PAIRS
    global _TOKEN_FAMILY_SYN_PAIRS
    global _NON_QUANTITY_RE
    global _FREQUENCY_RE
    global _FREQUENCY_LOOKUP
    global _PATIENT_DIRECTED_RE
    global _PATIENT_EXCEPTION_RE
    global _DOSE_UNIT_LOOKUP
    global _DOSE_UNIT_RE
    global _UNIT_SCAN_TOKEN_RE
    global _UNIT_24H_RE
    global _TOKEN_FAMILY_LOOKUP
    global _TOKEN_FAMILY_RE
    global _DATA_LOAD_ERROR

    try:
        nq_raw = _read_claim_json("non_quantity_phrases.json")
        freq_raw = _read_claim_json("frequency_equivalents.json")
        pd_raw = _read_claim_json("patient_directed_phrases.json")
        px_raw = _read_claim_json("patient_phrase_exceptions.json")
        du_raw = _read_claim_json("dose_units.json")
        tf_raw = _read_claim_json("token_families.json")

        _NON_QUANTITY_PHRASES = _validate_string_list_payload(nq_raw)
        _FREQUENCY_PHRASES = _validate_group_mapping_payload(freq_raw)
        _PATIENT_DIRECTED_PHRASES = _validate_string_list_payload(pd_raw)
        _PATIENT_EXCEPTION_PHRASES = _validate_string_list_payload(px_raw)
        _DOSE_UNIT_PAIRS = _validate_group_mapping_payload(du_raw)
        _TOKEN_FAMILY_SYN_PAIRS = _validate_token_families_payload(tf_raw)

        _NON_QUANTITY_RE = _build_phrase_boundary_regex(
            _NON_QUANTITY_PHRASES, flexible_hyphen_space=True
        )
        _FREQUENCY_LOOKUP = {_normalize_key(p): code for p, code in _FREQUENCY_PHRASES}
        _FREQUENCY_RE = _build_phrase_boundary_regex(
            [p for p, _ in _FREQUENCY_PHRASES], flexible_hyphen_space=True
        )
        _PATIENT_DIRECTED_RE = _build_phrase_boundary_regex(_PATIENT_DIRECTED_PHRASES)
        _PATIENT_EXCEPTION_RE = _build_phrase_boundary_regex(
            _PATIENT_EXCEPTION_PHRASES, flexible_hyphen_space=True
        )

        _TOKEN_FAMILY_LOOKUP = {
            _normalize_key(syn): (fam, mid) for syn, fam, mid in _TOKEN_FAMILY_SYN_PAIRS
        }
        _TOKEN_FAMILY_RE = _build_phrase_boundary_regex(
            [s for s, _, _ in _TOKEN_FAMILY_SYN_PAIRS], flexible_hyphen_space=True
        )

        _DOSE_UNIT_LOOKUP = {phrase: code for phrase, code in _DOSE_UNIT_PAIRS}
        ordered_units = sorted(_DOSE_UNIT_LOOKUP.keys(), key=len, reverse=True)
        unit_alt = "|".join(re.escape(u) for u in ordered_units)
        _DOSE_UNIT_RE = re.compile(rf"^(?:{unit_alt})$", re.IGNORECASE)
        _UNIT_SCAN_TOKEN_RE = re.compile(
            rf"\d+(?:\.\d+)+|\d+(?:\.\d+)?|\.\d+|"
            rf"(?<![a-z])(?:{unit_alt})(?![a-z0-9])|"
            rf"[a-z]+(?:-[a-z]+)?|-|[ \t]+|[^\sa-z\d-]+|\n+",
            re.IGNORECASE,
        )
        _UNIT_24H_RE = re.compile(
            rf"(?<![a-z])((?:{unit_alt})"
            rf"(?:[ \t]*(?:/|[ \t]+\bper\b)[ \t]*(?:{_NON_TIME_ALT}))*)"
            rf"(?:[ \t]*/[ \t]*24[ \t]*h(?:ours)?|"
            rf"[ \t]+(?:per|over|in)[ \t]+24[ \t]+(?:hours|h))(?![a-z0-9])",
            re.IGNORECASE,
        )
        _DATA_LOAD_ERROR = False
    except ValueError as exc:
        _DATA_LOAD_ERROR = True
        logger.warning("claim_check data_load_error: %s", type(exc).__name__)
    except Exception as exc:  # pragma: no cover - defensive fail-closed guard
        _DATA_LOAD_ERROR = True
        logger.warning("claim_check data_load_error: %s", type(exc).__name__)


_load_claim_data()


def _canon_decimal(value: Decimal) -> str | None:
    try:
        if not value.is_finite():
            return None
        normalized = value.normalize()
        text = format(normalized, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    except (InvalidOperation, ValueError):
        return None


def _canon_fraction(numerator: int, denominator: int, whole: int = 0) -> str | None:
    if denominator <= 0:
        return None
    val = Decimal(whole) + (Decimal(numerator) / Decimal(denominator)).quantize(
        Decimal("0.0001")
    )
    return _canon_decimal(val)


def _has_unicode_numeric_char(text: str) -> bool:
    for ch in text:
        try:
            unicodedata.numeric(ch)
            return True
        except (TypeError, ValueError):
            continue
    return False


def _normalize_token_spacing(norm_text: str) -> str:
    """Join separated letter+digit identifier tokens (`vitamin B 12`, `CYP 3A4`, `GLP1`)."""
    out = _CYP_SPACE_NORM_RE.sub(lambda m: f"cyp{m.group(1)}{m.group(2)}{m.group(3)}", norm_text)
    out = _VITAMIN_SPACE_NORM_RE.sub(r"vitamin \1\2", out)
    out = _LETTER_DIGIT_ID_NORM_RE.sub(r"\1\2", out)
    out = _GLP_RA_NORM_RE.sub(r"glp-\1", out)
    return out


def extract_token_family_members(
    text: str, *, _already_normalized: bool = False
) -> dict[str, set[str]]:
    """Extract `{family_name: set[member_id]}` for D-087 conflict checking."""
    if not text or _DATA_LOAD_ERROR:
        return {}
    norm = text if _already_normalized else _normalize_token_spacing(_normalize_common(text))
    families: dict[str, set[str]] = {}
    if _TOKEN_FAMILY_RE is not None:
        for match in _TOKEN_FAMILY_RE.finditer(norm):
            entry = _TOKEN_FAMILY_LOOKUP.get(re.sub(r"[\s-]+", " ", match.group(0).lower()))
            if entry is not None:
                fam_name, member_id = entry
                families.setdefault(fam_name, set()).add(member_id)
    for match in _CYP_TOKEN_RE.finditer(norm):
        families.setdefault("cyp", set()).add(match.group(1).lower())
    return families


def _strip_allowlisted_preprocessed(norm_text: str) -> str:
    out = _TOKEN_FAMILY_RE.sub(" ", norm_text) if _TOKEN_FAMILY_RE is not None else norm_text
    out = _CYP_TOKEN_RE.sub(" ", out)
    out = _ALLOWLIST_DIABETES_RE.sub(" ", out)
    out = _ALLOWLIST_VITAMIN_PHRASE_RE.sub(" ", out)
    return _EXPLICIT_ALLOWLIST_TOKENS_RE.sub(" ", out)


def _prepare_numeric_surface(
    text: str,
    *,
    already_preprocessed: bool = False,
    extract_freqs: bool = True,
    preserve_time_words: bool = False,
) -> tuple[str, set[str], list[str]]:
    """Run 2b non-quantity, 2c frequency, 2d comma/fraction normalization on text."""
    norm = text if already_preprocessed else _normalize_common(text, join_special_spaces=True)
    norm = _CARET_UNIT_EXPONENT_RE.sub(r"\1\2", norm)

    if _NON_QUANTITY_RE is not None:
        norm = _NON_QUANTITY_RE.sub(" ", norm)

    if preserve_time_words:
        norm = _ONCE_WEEK_MONTH_RE.sub(
            lambda m: " weekly " if m.group(1) else " monthly ", norm
        )
    else:
        norm = _ONCE_WEEK_MONTH_RE.sub(" ", norm)

    freq_tokens: set[str] = set()
    if _FREQUENCY_RE is not None:
        def _replace_freq(match: re.Match[str]) -> str:
            raw_freq = match.group(0)
            if extract_freqs:
                key = re.sub(r"[\s-]+", " ", raw_freq.lower())
                code = _FREQUENCY_LOOKUP.get(key)
                if code:
                    freq_tokens.add(code)
            if preserve_time_words:
                low_freq = raw_freq.lower()
                if low_freq.endswith("daily") or low_freq in ("every 24 hours", "24-hourly"):
                    return " daily "
                if low_freq.endswith("a day"):
                    return " a day "
            return " "

        norm = _FREQUENCY_RE.sub(_replace_freq, norm)

    norm = _COMMA_GROUPED_NUMBER_RE.sub(lambda m: m.group(0).replace(",", ""), norm)
    if _UNIT_24H_RE is not None:
        norm = _UNIT_24H_RE.sub(r"\1/day", norm)

    fraction_values: list[str] = []

    def _replace_mixed_fraction(match: re.Match[str]) -> str:
        whole, num, den = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= num < den <= 16:
            canon = _canon_fraction(num, den, whole=whole)
            if canon is not None:
                fraction_values.append(canon)
                return f" {canon} "
        return match.group(0)

    def _replace_fraction(match: re.Match[str]) -> str:
        num, den = int(match.group(1)), int(match.group(2))
        if 1 <= num < den <= 16:
            canon = _canon_fraction(num, den)
            if canon is not None:
                fraction_values.append(canon)
                return f" {canon} "
        return match.group(0)

    norm = _MIXED_FRACTION_RE.sub(_replace_mixed_fraction, norm)
    norm = _STANDALONE_FRACTION_RE.sub(_replace_fraction, norm)

    def _replace_word_fraction(match: re.Match[str]) -> str:
        num_w = match.group(1).lower()
        den_w = match.group(2).lower()
        num = _FRAC_NUM_WORDS.get(num_w)
        den = _FRAC_DEN_WORDS.get(den_w)
        if num is not None and den is not None and num <= den:
            canon = _canon_fraction(num, den)
            if canon is not None:
                fraction_values.append(canon)
                return f" {canon} "
        return match.group(0)

    norm = _FRACTIONAL_WORDS_RE.sub(_replace_word_fraction, norm)
    return norm, freq_tokens, fraction_values


def _extract_number_values_impl(
    text: str,
    *,
    mark_unparsed: bool = False,
    sentence_side: bool = False,
    already_preprocessed: bool = False,
    raw_has_nl: bool = False,
) -> set[str]:
    if not text or _DATA_LOAD_ERROR:
        return set()

    has_nl = raw_has_nl or (not already_preprocessed and _has_raw_nl_category(text))

    norm, freq_tokens, _ = _prepare_numeric_surface(
        text, already_preprocessed=already_preprocessed, extract_freqs=True
    )
    values: set[str] = set(freq_tokens)
    if mark_unparsed and has_nl:
        values.add("UNPARSED")

    if sentence_side:
        for grp in _ORDINARY_SPACE_GROUPED_RE.finditer(norm):
            joined = grp.group(0).replace(" ", "")
            try:
                c = _canon_decimal(Decimal(joined))
                if c is not None:
                    values.add(c)
            except InvalidOperation:
                pass

    total = Decimal(0)
    group = Decimal(0)
    active = False
    has_scale = False
    is_digit_val = False

    def _flush_accum() -> None:
        nonlocal total, group, active, has_scale, is_digit_val
        if active:
            canon = _canon_decimal(total + group)
            if canon is not None:
                values.add(canon)
        total = Decimal(0)
        group = Decimal(0)
        active = False
        has_scale = False
        is_digit_val = False

    raw_tokens = [m.group(0) for m in _SCAN_TOKEN_RE.finditer(norm)]
    tokens: list[str] = []
    for tok in raw_tokens:
        if "-" in tok and len(tok) > 1 and tok[0].isalpha():
            parts = tok.split("-")
            for idx, part in enumerate(parts):
                if idx > 0:
                    tokens.append(" ")
                tokens.append(part)
        else:
            tokens.append(tok)

    for tok in tokens:
        if not tok or tok.isspace():
            continue

        if tok == "a" and not active:
            continue

        if tok == "and" and active and has_scale and not is_digit_val:
            continue

        if tok[0].isdigit() or (tok.startswith(".") and len(tok) > 1 and tok[1].isdigit()):
            if tok.count(".") > 1:
                _flush_accum()
                for part in tok.split("."):
                    if part:
                        try:
                            c = _canon_decimal(Decimal(part))
                            if c is not None:
                                values.add(c)
                        except InvalidOperation:
                            if mark_unparsed and _has_unicode_numeric_char(part):
                                values.add("UNPARSED")
                continue
            try:
                dec = Decimal(tok)
            except InvalidOperation:
                _flush_accum()
                if mark_unparsed and _has_unicode_numeric_char(tok):
                    values.add("UNPARSED")
                continue
            _flush_accum()
            group = dec
            active = True
            has_scale = False
            is_digit_val = True
            continue

        if tok in _SCALE_WORDS:
            mult = _SCALE_WORDS[tok]
            if not active:
                group = Decimal(1)
                active = True
            if mult == 100:
                base = group if group > 0 else Decimal(1)
                group = base * Decimal(100)
            else:
                base = group if group > 0 else Decimal(1)
                total += base * Decimal(mult)
                group = Decimal(0)
            has_scale = True
            is_digit_val = False
            continue

        if tok in _SMALL_OR_TENS_WORDS:
            val = _SMALL_OR_TENS_WORDS[tok]
            if is_digit_val:
                _flush_accum()
                group = Decimal(val)
                active = True
            elif not active:
                group = Decimal(val)
                active = True
            elif group == 0:
                group = Decimal(val)
            elif group % 100 == 0 and val < 100:
                group += Decimal(val)
            elif int(group) % 100 in _TENS_WORDS.values() and 1 <= val <= 9:
                group += Decimal(val)
            else:
                _flush_accum()
                group = Decimal(val)
                active = True
            continue

        _flush_accum()

        if tok in _STANDALONE_QUANTITY_WORDS:
            values.add(_STANDALONE_QUANTITY_WORDS[tok])
            continue

        if mark_unparsed and _has_unicode_numeric_char(tok):
            values.add("UNPARSED")

    _flush_accum()
    return values


def extract_number_values(text: str, *, sentence_side: bool = False) -> set[str]:
    """Extract canonical numeric values and frequency tokens from clinical text."""
    return _extract_number_values_impl(
        text,
        mark_unparsed=sentence_side,
        sentence_side=sentence_side,
        already_preprocessed=False,
    )


def _consume_denominators(
    norm: str, pos: int, *, sentence_side: bool = False
) -> tuple[tuple[str, ...], int]:
    """Parse D-091/D-092 denoms; `/<unk>` fails closed both sides, `per <unk>` sentence only."""
    denoms: list[str] = []
    cur = pos
    while cur < len(norm):
        ignored = _IGNORED_DOSE_DENOM_RE.match(norm, cur)
        if ignored:
            cur = ignored.end()
            continue
        slash_m = _SLASH_DENOM_STEP_RE.match(norm, cur)
        if slash_m:
            raw = re.sub(r"\s+", " ", slash_m.group(1).lower()).strip()
            canon_denom = _NON_TIME_DENOM_ALIASES.get(raw) or _TIME_DENOM_MAP.get(raw)
            if canon_denom:
                denoms.append(canon_denom)
            cur = slash_m.end()
            continue
        prep_m = _PREP_DENOM_STEP_RE.match(norm, cur)
        if prep_m:
            raw = re.sub(r"\s+", " ", (prep_m.group(1) or prep_m.group(2)).lower()).strip()
            canon_denom = _NON_TIME_DENOM_ALIASES.get(raw) or _TIME_DENOM_MAP.get(raw)
            if canon_denom:
                denoms.append(canon_denom)
            cur = prep_m.end()
            continue
        unk_slash_m = _UNKNOWN_SLASH_DENOM_STEP_RE.match(norm, cur)
        if unk_slash_m:
            denoms.append(f"?{unk_slash_m.group(1).lower()}")
            cur = unk_slash_m.end()
            break
        unk_per_m = _UNKNOWN_PER_DENOM_STEP_RE.match(norm, cur)
        if unk_per_m:
            if sentence_side:
                denoms.append(f"?{unk_per_m.group(1).lower()}")
                cur = unk_per_m.end()
            break
        break
    return tuple(denoms), cur


UnitTuple = tuple[str, str, tuple[str, ...]]
_TIME_DENOM_VALUES: frozenset[str] = frozenset({"day", "h", "min", "week", "month"})
_STRICT_ONE_SIDED_TIMES: frozenset[str] = frozenset({"week", "month"})


def _split_unit_denoms(dens: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    size_conc = tuple(
        d for d in dens if d not in _TIME_DENOM_VALUES and not d.startswith("?")
    )
    time_or_unknown = tuple(
        d for d in dens if d in _TIME_DENOM_VALUES or d.startswith("?")
    )
    return size_conc, time_or_unknown


def _has_strict_time_or_unknown(time_dens: tuple[str, ...]) -> bool:
    return any(d in _STRICT_ONE_SIDED_TIMES or d.startswith("?") for d in time_dens)


def unit_pair_matches(sent_pair: UnitTuple, cited_pairs: set[UnitTuple]) -> bool:
    """Return True if `sent_pair` matches any cited pair per D-090/D-091."""
    s_val, s_base, s_dens = sent_pair
    s_size, s_time = _split_unit_denoms(s_dens)
    s_strict = _has_strict_time_or_unknown(s_time)
    for c_val, c_base, c_dens in cited_pairs:
        if s_val != c_val or s_base != c_base:
            continue
        c_size, c_time = _split_unit_denoms(c_dens)
        if s_size != c_size:
            continue
        if s_strict or _has_strict_time_or_unknown(c_time):
            if s_time == c_time:
                return True
        elif not s_time or not c_time or s_time == c_time:
            return True
    return False


def _extract_part_unit_pairs(
    part_text: str, *, already_preprocessed: bool, sentence_side: bool = False
) -> set[UnitTuple]:
    """Extract unit pairs from a single sentence part with anchored D-093 hints."""
    pre_check = (
        part_text
        if already_preprocessed
        else _normalize_common(part_text, join_special_spaces=True)
    )
    norm, _, _ = _prepare_numeric_surface(
        pre_check,
        already_preprocessed=True,
        extract_freqs=False,
        preserve_time_words=True,
    )

    pairs: set[UnitTuple] = set()
    total = Decimal(0)
    group = Decimal(0)
    active = False
    has_scale = False
    is_digit_val = False
    saw_range_sep = False
    in_between = False
    pending_range_vals: list[str] = []

    def _reset_number(*, clear_range: bool = True, clear_between: bool = True) -> None:
        nonlocal total, group, active, has_scale, is_digit_val, saw_range_sep, in_between
        total = Decimal(0)
        group = Decimal(0)
        active = False
        has_scale = False
        is_digit_val = False
        saw_range_sep = False
        if clear_between:
            in_between = False
        if clear_range:
            pending_range_vals.clear()

    def _with_hint(dens: tuple[str, ...], hint_time: str | None) -> tuple[str, ...]:
        if hint_time is not None and not any(
            d in _TIME_DENOM_VALUES or d.startswith("?") for d in dens
        ):
            return dens + (hint_time,)
        return dens

    span_tokens: list[tuple[str, int, int]] = []
    for m in _UNIT_SCAN_TOKEN_RE.finditer(norm):
        tok = m.group(0)
        if "-" in tok and len(tok) > 1 and tok[0].isalpha():
            offset = m.start()
            parts = tok.split("-")
            for idx, part in enumerate(parts):
                if idx > 0:
                    span_tokens.append(("-", offset, offset + 1))
                    offset += 1
                span_tokens.append((part, offset, offset + len(part)))
                offset += len(part)
        else:
            span_tokens.append((tok, m.start(), m.end()))

    consumed_until = 0
    for tok, start, end in span_tokens:
        if start < consumed_until or not tok:
            continue

        if tok.isspace():
            if "\n" in tok:
                _reset_number()
            continue

        if tok == "-":
            if active:
                saw_range_sep = True
            else:
                _reset_number()
            continue

        if tok in ("to", "or"):
            if active and not saw_range_sep:
                saw_range_sep = True
            else:
                _reset_number()
            continue

        if tok.lower() == "between":
            _reset_number()
            in_between = True
            continue

        if tok == "a" and not active:
            continue

        if tok == "and":
            if active and has_scale and not is_digit_val:
                continue
            if active and not saw_range_sep and in_between:
                saw_range_sep = True
                in_between = False
            else:
                _reset_number()
            continue

        if tok[0].isdigit() or (tok.startswith(".") and len(tok) > 1 and tok[1].isdigit()):
            if tok.count(".") > 1:
                _reset_number()
                continue
            try:
                dec = Decimal(tok)
            except InvalidOperation:
                _reset_number()
                continue
            if active and saw_range_sep:
                prev_canon = _canon_decimal(total + group)
                if prev_canon is not None:
                    pending_range_vals.append(prev_canon)
                _reset_number(clear_range=False, clear_between=False)
            else:
                _reset_number(clear_between=active)
            group = dec
            active = True
            has_scale = False
            is_digit_val = True
            continue

        if tok in _SCALE_WORDS:
            if active and saw_range_sep:
                prev_canon = _canon_decimal(total + group)
                if prev_canon is not None:
                    pending_range_vals.append(prev_canon)
                _reset_number(clear_range=False, clear_between=False)
            mult = _SCALE_WORDS[tok]
            if not active:
                group = Decimal(1)
                active = True
            if mult == 100:
                base = group if group > 0 else Decimal(1)
                group = base * Decimal(100)
            else:
                base = group if group > 0 else Decimal(1)
                total += base * Decimal(mult)
                group = Decimal(0)
            has_scale = True
            is_digit_val = False
            continue

        if tok in _SMALL_OR_TENS_WORDS:
            val = _SMALL_OR_TENS_WORDS[tok]
            if active and saw_range_sep:
                prev_canon = _canon_decimal(total + group)
                if prev_canon is not None:
                    pending_range_vals.append(prev_canon)
                _reset_number(clear_range=False, clear_between=False)
                group = Decimal(val)
                active = True
            elif is_digit_val:
                _reset_number()
                group = Decimal(val)
                active = True
            elif not active:
                group = Decimal(val)
                active = True
            elif group == 0:
                group = Decimal(val)
            elif group % 100 == 0 and val < 100:
                group += Decimal(val)
            elif int(group) % 100 in _TENS_WORDS.values() and 1 <= val <= 9:
                group += Decimal(val)
            else:
                _reset_number()
                group = Decimal(val)
                active = True
            continue

        if tok in ("half", "quarter") and (not active or saw_range_sep):
            if active and saw_range_sep:
                prev_canon = _canon_decimal(total + group)
                if prev_canon is not None:
                    pending_range_vals.append(prev_canon)
                _reset_number(clear_range=False, clear_between=False)
            group = Decimal("0.5") if tok == "half" else Decimal("0.25")
            active = True
            is_digit_val = False
            continue

        if active and _DOSE_UNIT_RE.match(tok):
            canonical_unit = _DOSE_UNIT_LOOKUP.get(tok.lower())
            canon_num = _canon_decimal(total + group)
            denoms, new_pos = _consume_denominators(norm, end, sentence_side=sentence_side)
            hint_m = _TRAILING_TIME_HINT_RE.match(norm, new_pos)
            hint_time = hint_m.lastgroup if hint_m else None
            consumed_until = hint_m.end() if hint_m else new_pos
            final_dens = _with_hint(denoms, hint_time)
            if canonical_unit and canon_num is not None:
                pairs.add((canon_num, canonical_unit, final_dens))
                for r_val in pending_range_vals:
                    pairs.add((r_val, canonical_unit, final_dens))
            _reset_number()
            continue

        _reset_number()

    return pairs


def _extract_number_unit_pairs_impl(
    text: str, *, already_preprocessed: bool = False, sentence_side: bool = False
) -> set[UnitTuple]:
    """Extract `(value, base_unit, denominators)` tuples across sentence parts."""
    if not text or _DATA_LOAD_ERROR or _UNIT_SCAN_TOKEN_RE is None or _DOSE_UNIT_RE is None:
        return set()
    pre = text if already_preprocessed else _normalize_common(text, join_special_spaces=True)
    pairs: set[UnitTuple] = set()
    for part in _SENTENCE_PART_SPLIT_RE.split(pre):
        if part and part.strip():
            pairs.update(
                _extract_part_unit_pairs(
                    part, already_preprocessed=True, sentence_side=sentence_side
                )
            )
    return pairs


def extract_number_unit_pairs(text: str, *, sentence_side: bool = False) -> set[UnitTuple]:
    """Extract `(value, base_unit, denominators)` tuples from text (D-086/D-088)."""
    return _extract_number_unit_pairs_impl(
        text, already_preprocessed=False, sentence_side=sentence_side
    )


def has_patient_directed_wording(text: str) -> bool:
    """Return True when text contains a banned patient-directed phrase (D-085)."""
    if not text or _DATA_LOAD_ERROR or _PATIENT_DIRECTED_RE is None:
        return False
    norm = _normalize_common(text, join_special_spaces=False).strip()
    if _PATIENT_EXCEPTION_RE is not None:
        norm = _PATIENT_EXCEPTION_RE.sub(" ", norm)
    return bool(_PATIENT_DIRECTED_RE.search(norm))


def _claim_check_piece_inner(
    cleaned: str,
    chunk_map: dict[str, CitationMetadata],
) -> str | None:
    from .honesty_flags import (
        _iter_valid_citation_matches,
        _parse_bracket_parts,
        _split_after_valid_citation_runs,
        _split_sentence_boundaries_strict,
        _strip_valid_citation_brackets,
    )

    number_missing = False
    token_conflict = False
    unit_mismatch = False
    patient_wording = False

    for sent_part in _split_sentence_boundaries_strict(cleaned):
        for sub in _split_after_valid_citation_runs(sent_part, chunk_map):
            if not sub.strip():
                continue
            sub_matches = _iter_valid_citation_matches(sub, chunk_map)
            cited_ids: list[str] = []
            for m in sub_matches:
                for cid in _parse_bracket_parts(m.group(1)):
                    if cid in chunk_map:
                        cited_ids.append(cid)

            sub_no_cites = _strip_valid_citation_brackets(sub, chunk_map)

            if CLAIM_CHECK_NUMBERS or CLAIM_CHECK_UNIT_PAIRS:
                raw_nl = _has_raw_nl_category(sub_no_cites)
                sent_pre = _normalize_token_spacing(
                    _normalize_common(sub_no_cites, join_special_spaces=True)
                )
                cited_pres = [
                    _normalize_token_spacing(
                        _normalize_common(chunk_map[cid].text, join_special_spaces=True)
                    )
                    for cid in cited_ids
                ]

                if CLAIM_CHECK_NUMBERS:
                    sent_fams = extract_token_family_members(
                        sent_pre, _already_normalized=True
                    )
                    if sent_fams:
                        cited_fams: dict[str, set[str]] = {}
                        for src_pre in cited_pres:
                            for fam_k, fam_members in extract_token_family_members(
                                src_pre, _already_normalized=True
                            ).items():
                                cited_fams.setdefault(fam_k, set()).update(fam_members)
                        for fam_k, sent_members in sent_fams.items():
                            passage_members = cited_fams.get(fam_k)
                            if passage_members:
                                if not sent_members.issubset(passage_members):
                                    token_conflict = True

                sent_clean = _strip_allowlisted_preprocessed(sent_pre)
                cited_cleans = [_strip_allowlisted_preprocessed(p) for p in cited_pres]

                if CLAIM_CHECK_NUMBERS:
                    sent_nums = _extract_number_values_impl(
                        sent_clean,
                        mark_unparsed=True,
                        sentence_side=True,
                        already_preprocessed=True,
                        raw_has_nl=raw_nl,
                    )
                    if sent_nums:
                        cited_nums: set[str] = set()
                        for src_clean in cited_cleans:
                            cited_nums.update(
                                _extract_number_values_impl(
                                    src_clean,
                                    mark_unparsed=False,
                                    sentence_side=False,
                                    already_preprocessed=True,
                                    raw_has_nl=False,
                                )
                            )
                        if not sent_nums.issubset(cited_nums):
                            number_missing = True

                if CLAIM_CHECK_UNIT_PAIRS:
                    sent_pairs = _extract_number_unit_pairs_impl(
                        sent_clean, already_preprocessed=True, sentence_side=True
                    )
                    if sent_pairs:
                        cited_pairs: set[UnitTuple] = set()
                        for src_clean in cited_cleans:
                            cited_pairs.update(
                                _extract_number_unit_pairs_impl(
                                    src_clean, already_preprocessed=True, sentence_side=False
                                )
                            )
                        if any(
                            not unit_pair_matches(sp, cited_pairs) for sp in sent_pairs
                        ):
                            unit_mismatch = True

            if CLAIM_CHECK_PATIENT_WORDING:
                if has_patient_directed_wording(sub_no_cites):
                    patient_wording = True

    reasons: list[str] = []
    if number_missing:
        reasons.append("number_missing")
    if token_conflict:
        reasons.append("token_conflict")
    if unit_mismatch:
        reasons.append("unit_mismatch")
    if patient_wording:
        reasons.append("patient_wording")
    return ", ".join(reasons) if reasons else None


def claim_check_piece(
    cleaned: str,
    chunk_map: dict[str, CitationMetadata],
) -> str | None:
    """Verify numbers, token families, compound unit pairs, and wording (D-082..D-088)."""
    if not CLAIM_CHECK_NUMBERS and not CLAIM_CHECK_PATIENT_WORDING and not CLAIM_CHECK_UNIT_PAIRS:
        return None
    if _DATA_LOAD_ERROR:
        return "data_load_error"
    try:
        return _claim_check_piece_inner(cleaned, chunk_map)
    except Exception as exc:
        logger.warning("claim_check check_error: %s", type(exc).__name__)
        return "check_error"
