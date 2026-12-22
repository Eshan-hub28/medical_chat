"""F-025 randomized streaming and claim-gate invariant fuzz test (D-085/D-086)."""

from __future__ import annotations

import random
import re
import subprocess
import time
import types
from pathlib import Path
from typing import Any

import pytest
from orchestrator.honesty_flags import (
    NO_ANSWER_IN_SOURCES,
    REMOVED_UNCITED_DOSE_TEXT,
    REMOVED_UNCITED_STATEMENT_TEXT,
    REMOVED_UNSUPPORTED_CLAIM_TEXT,
    SentenceStreamGate,
    gate_answer_text,
)
from orchestrator.models import CitationMetadata

_QTOK_RE = re.compile(r"\bQTOK_[A-Z]+\b")
_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|?$")
_BARE_MARKERS = frozenset(
    {
        REMOVED_UNCITED_DOSE_TEXT,
        REMOVED_UNCITED_STATEMENT_TEXT,
        REMOVED_UNSUPPORTED_CLAIM_TEXT,
    }
)


def _fuzz_chunks() -> list[CitationMetadata]:
    return [
        CitationMetadata(
            chunk_id="c1",
            source_id="src-1",
            source_org="openFDA",
            title="Test Label 1",
            year=2025,
            evidence_tier=1,
            source_url="https://example.org/1",
            parent_section="Dosing",
            text="Give 3 mL for 8 kg. Dose 500 mg twice daily. 220 mg max.",
            score=0.95,
        ),
        CitationMetadata(
            chunk_id="c2",
            source_id="src-2",
            source_org="ICMR",
            title="Test Guideline 2",
            year=2025,
            evidence_tier=1,
            source_url="https://example.org/2",
            parent_section="Dosing",
            text="Maximum 2 g daily.",
            score=0.90,
        ),
        CitationMetadata(
            chunk_id="c3",
            source_id="src-3",
            source_org="ICMR",
            title="Test Guideline 3",
            year=2025,
            evidence_tier=1,
            source_url="https://example.org/3",
            parent_section="Interactions",
            text="Indicated in type 2 diabetes mellitus; metabolized via CYP2D6.",
            score=0.88,
        ),
        CitationMetadata(
            chunk_id="c4",
            source_id="src-4",
            source_org="ICMR",
            title="Test Guideline 4",
            year=2025,
            evidence_tier=1,
            source_url="https://example.org/4",
            parent_section="Schedule",
            text="Standard 500 mg/day; maintenance 15 mg once weekly.",
            score=0.85,
        ),
    ]


def _build_snippet_catalog() -> list[tuple[str, str, set[str], set[str]]]:
    """Return `(kind_name, text, allowed_qtoks, forbidden_qtoks)` blocks."""
    return [
        # Existing gate kinds
        ("cited_prose", "Dose is 500 mg every 12 hours QTOK_CA [c1].", {"QTOK_CA"}, set()),
        ("cited_prose_max", "Maximum is 220 mg QTOK_CB [c1].", {"QTOK_CB"}, set()),
        ("cited_prose_c2", "Maximum is 2 g daily QTOK_CC [c2].", {"QTOK_CC"}, set()),
        ("uncited_prose", "Monitor renal function regularly QTOK_UA.", set(), {"QTOK_UA"}),
        ("uncited_dose", "Give 999 mg daily QTOK_UB.", set(), {"QTOK_UB"}),
        (
            "neutral_heading_cited",
            "## Dosing\nGive 3 mL for 8 kg QTOK_HA [c1].",
            {"QTOK_HA"},
            set(),
        ),
        ("claim_heading", "## Safe in pregnancy QTOK_HB", set(), {"QTOK_HB"}),
        (
            "neutral_table_cited",
            "| Weight | Dose |\n|---|---|\n| 8 kg | 3 mL QTOK_TA [c1] |",
            {"QTOK_TA"},
            set(),
        ),
        (
            "cited_header_table",
            "| Weight | Dose 500 mg QTOK_TB [c1] |\n|---|---|\n| 8 kg | 3 mL QTOK_TC [c1] |",
            {"QTOK_TB", "QTOK_TC"},
            set(),
        ),
        (
            "claim_header_table",
            "| Safe in pregnancy | QTOK_TD |\n|---|---|\n| Adult | 500 mg QTOK_TE [c1] |",
            set(),
            {"QTOK_TD", "QTOK_TE"},
        ),
        (
            "numeric_header_table",
            "| Weight 10 kg | Volume |\n|---|---|\n| 8 kg | 3 mL QTOK_TF [c1] |",
            set(),
            {"QTOK_TF"},
        ),
        ("sentinel_only", NO_ANSWER_IN_SOURCES, set(), set()),
        ("marker_dose", REMOVED_UNCITED_DOSE_TEXT, set(), set()),
        ("marker_stmt", REMOVED_UNCITED_STATEMENT_TEXT, set(), set()),
        ("marker_claim", REMOVED_UNSUPPORTED_CLAIM_TEXT, set(), set()),
        # D-082/D-084/D-085/D-086 claim kinds
        ("claim_supported_words", "Maximum is two g daily QTOK_SA [c2].", {"QTOK_SA"}, set()),
        ("claim_supported_dec", "Take 500.0 mg twice daily QTOK_SB [c1].", {"QTOK_SB"}, set()),
        ("claim_supported_range", "Values 3 to 8 apply QTOK_SC [c1].", {"QTOK_SC"}, set()),
        (
            "claim_supported_unit_dash",
            "Give 500-mg dose 12-hourly QTOK_SD [c1].",
            {"QTOK_SD"},
            set(),
        ),
        (
            "claim_supported_case_series",
            "In this case series, max 220 mg QTOK_SE [c1].",
            {"QTOK_SE"},
            set(),
        ),
        ("claim_unsupported_num", "Give 750 mg twice daily QTOK_FA [c1].", set(), {"QTOK_FA"}),
        (
            "claim_borrowed_subparts",
            "Give 2 g QTOK_FB [c1] and 500 mg QTOK_FC [c2].",
            set(),
            {"QTOK_FB", "QTOK_FC"},
        ),
        (
            "claim_invalid_bracket_tail",
            "Dose 500 mg [c1] extra QTOK_FD [fake].",
            set(),
            {"QTOK_FD"},
        ),
        ("claim_patient_wording", "Give 500 mg in this patient QTOK_FE [c1].", set(), {"QTOK_FE"}),
        ("claim_22_vs_220", "Maximum is 22 mg QTOK_FF [c1].", set(), {"QTOK_FF"}),
        ("claim_fullwidth_bad", "Maximum \uff17\uff15\uff10 mg QTOK_FG [c1].", set(), {"QTOK_FG"}),
        ("claim_fullwidth_ok", "Maximum \uff12\uff12\uff10 mg QTOK_SG [c1].", {"QTOK_SG"}, set()),
        ("claim_superscript", "Give 50\u00b2 mg QTOK_FH [c1].", set(), {"QTOK_FH"}),
        ("claim_number_word", "Give seven hundred mg QTOK_FI [c1].", set(), {"QTOK_FI"}),
        ("claim_glued_num", "Give 750mg QTOK_FJ [c1].", set(), {"QTOK_FJ"}),
        ("claim_range_bad", "Give 3-99 mg QTOK_FK [c1].", set(), {"QTOK_FK"}),
        (
            "claim_table_unsupported_row",
            "| Weight | Dose |\n|---|---|\n"
            "| 8 kg | 3 mL QTOK_SH [c1] |\n"
            "| 12 kg | 4.5 mL QTOK_FL [c1] |",
            {"QTOK_SH"},
            {"QTOK_FL"},
        ),
        ("bypass_md_asterisk", "Give **3**8 mg QTOK_FM [c1].", set(), {"QTOK_FM"}),
        ("bypass_md_backtick", "Give 3`8` mg QTOK_FN [c1].", set(), {"QTOK_FN"}),
        ("bypass_md_link_split", "Give 3[](x)8 mg QTOK_IA [c1].", set(), {"QTOK_IA"}),
        ("bypass_html_entity", "Give &#50;5 mg QTOK_FO [c1].", set(), {"QTOK_FO"}),
        ("bypass_ascii_space_join", "Take 2 500 mg QTOK_FP [c1].", set(), {"QTOK_FP"}),
        ("bypass_thin_space_join", "Give 2\u2009500 mg QTOK_FQ [c1].", set(), {"QTOK_FQ"}),
        (
            "bypass_allowlist_dm1",
            "In type 1 diabetes use therapy QTOK_FR [c3].",
            set(),
            {"QTOK_FR"},
        ),
        ("bypass_dm1_dbl_space", "In type  1 diabetes QTOK_IB [c3].", set(), {"QTOK_IB"}),
        ("bypass_dm1_tab", "In type\t1 diabetes QTOK_IC [c3].", set(), {"QTOK_IC"}),
        ("bypass_dm1_iddm", "Use IDDM protocol QTOK_ID [c3].", set(), {"QTOK_ID"}),
        ("bypass_dm1_hyphen", "In type-1 diabetic adults QTOK_IE [c3].", set(), {"QTOK_IE"}),
        ("conflict_cyp3a4", "Avoid CYP3A4 inhibitors QTOK_CBY [c3].", set(), {"QTOK_CBY"}),
        ("conflict_cyp3a_50", "With CYP3A 50 mg daily QTOK_IF [c3].", set(), {"QTOK_IF"}),
        ("conflict_cyp2c_19", "With CYP2C 19 mg QTOK_IG [c3].", set(), {"QTOK_IG"}),
        ("bypass_allowlist_hba1c", "Target HbA1c below 7 QTOK_FS [c1].", set(), {"QTOK_FS"}),
        ("bypass_unparsed_cjk", "Give \u4e94\u5341 mg QTOK_FT [c1].", set(), {"QTOK_FT"}),
        ("bypass_unparsed_ethiopic", "Give \u136d mg QTOK_FU [c1].", set(), {"QTOK_FU"}),
        ("bypass_unparsed_nl", "Give \u216b mg QTOK_IH [c1].", set(), {"QTOK_IH"}),
        ("bypass_patient_double_sp", "Monitor this  patient QTOK_FV [c1].", set(), {"QTOK_FV"}),
        ("bypass_patient_bold", "Monitor this **patient** QTOK_FW [c1].", set(), {"QTOK_FW"}),
        ("bypass_unit_mcg", "Give 500 mcg QTOK_FX [c1].", set(), {"QTOK_FX"}),
        ("bypass_unit_g", "Give 500 g QTOK_FY [c1].", set(), {"QTOK_FY"}),
        ("bypass_unit_c2_mg", "Give 2 mg daily QTOK_FZ [c2].", set(), {"QTOK_FZ"}),
        ("bypass_compound_mg_kg", "Give 500 mg/kg QTOK_II [c1].", set(), {"QTOK_II"}),
        ("bypass_compound_ml_kg", "Give 3 mL/kg QTOK_IJ [c1].", set(), {"QTOK_IJ"}),
        ("bypass_range_mcg", "Give 3-8 mcg QTOK_IK [c1].", set(), {"QTOK_IK"}),
        ("bypass_unit_ng", "Give 500 ng QTOK_IL [c1].", set(), {"QTOK_IL"}),
        ("bypass_time_hour_word", "Give 500 mg/hour QTOK_IM [c4].", set(), {"QTOK_IM"}),
        ("bypass_weekly_daily", "Give 15 mg daily QTOK_IN [c4].", set(), {"QTOK_IN"}),
    ]


def _feed_slices(
    text: str, chunks: list[CitationMetadata], slice_sizes: list[int] | None
) -> tuple[str, list[str]]:
    gate = SentenceStreamGate(chunks, statement_gate=True)
    parts: list[str] = []
    if slice_sizes is None:
        emitted = gate.feed(text)
        if emitted:
            parts.append(emitted)
    else:
        pos = 0
        idx = 0
        while pos < len(text):
            step = slice_sizes[idx % len(slice_sizes)]
            idx += 1
            emitted = gate.feed(text[pos : pos + step])
            if emitted:
                parts.append(emitted)
            pos += step
    tail = gate.flush()
    if tail:
        parts.append(tail)
    return "".join(parts), [f.flag_type for f in gate.flags]


def _assert_table_invariants(output: str) -> None:
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if _TABLE_SEP_RE.match(line.strip()) and i + 1 < len(lines):
            assert lines[i + 1].strip() not in _BARE_MARKERS, (
                f"Bare marker directly under table separator: {output!r}"
            )
            header = lines[i - 1] if i >= 1 else ""
            if (
                "[c1]" not in header
                and "[c2]" not in header
                and "[c3]" not in header
                and "[c4]" not in header
            ):
                # Every neutral table header+separator must have >= 1 cited data row
                has_cited_row = False
                j = i + 1
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    if (
                        "[c1]" in lines[j]
                        or "[c2]" in lines[j]
                        or "[c3]" in lines[j]
                        or "[c4]" in lines[j]
                    ):
                        has_cited_row = True
                    j += 1
                assert has_cited_row, f"Neutral table header+separator lacks cited row: {output!r}"


def _load_head_honesty_flags() -> Any | None:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "show", "HEAD:services/orchestrator/honesty_flags.py"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    mod = types.ModuleType("orchestrator._head_honesty_flags")
    mod.__package__ = "orchestrator"
    try:
        code = compile(proc.stdout, "<HEAD:honesty_flags.py>", "exec")
        exec(code, mod.__dict__)
    except Exception:
        return None
    return mod


@pytest.mark.fuzz
def test_f025_randomized_streaming_and_claim_gate_fuzz() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261221)
    chunks = _fuzz_chunks()
    catalog = _build_snippet_catalog()
    head_mod = _load_head_honesty_flags()
    newly_visible_vs_head = 0
    head_had_forbidden = 0

    for doc_idx in range(3460):
        count = rng.randint(1, 5)
        picked = [rng.choice(catalog) for _ in range(count)]
        # Combine randomly sampled allowed/forbidden blocks
        seps = [rng.choice(["\n", "\n\n"]) for _ in range(count - 1)]
        doc_parts: list[str] = []
        allowed: set[str] = set()
        forbidden: set[str] = set()
        for slot_i, (_kind, text, ok, bad) in enumerate(picked):
            doc_parts.append(text)
            if slot_i < len(seps):
                doc_parts.append(seps[slot_i])
            allowed.update(ok)
            forbidden.update(bad)

        full_doc = "".join(doc_parts)
        is_truncated = rng.random() < 0.25
        if is_truncated and len(full_doc) > 1:
            cut = rng.randint(1, len(full_doc) - 1)
            doc = full_doc[:cut]
        else:
            doc = full_doc

        sync_out, sync_flags_objs = gate_answer_text(doc, chunks, statement_gate=True)
        sync_flags = [f.flag_type for f in sync_flags_objs]

        # Whole + char-by-char + 5 random splits of 1..17 chars
        whole_out, whole_flags = _feed_slices(doc, chunks, None)
        char_out, char_flags = _feed_slices(doc, chunks, [1])
        assert whole_out == sync_out, f"doc={doc_idx} whole mismatch"
        assert whole_flags == sync_flags, f"doc={doc_idx} whole flags mismatch"
        assert char_out == sync_out, f"doc={doc_idx} char mismatch"
        assert char_flags == sync_flags, f"doc={doc_idx} char flags mismatch"

        for _ in range(5):
            splits = [rng.randint(1, 17) for _ in range(8)]
            r_out, r_flags = _feed_slices(doc, chunks, splits)
            assert r_out == sync_out, f"doc={doc_idx} random split mismatch"
            assert r_flags == sync_flags, f"doc={doc_idx} random flags mismatch"

        emitted_tokens = set(_QTOK_RE.findall(sync_out))
        leaked = emitted_tokens & forbidden
        assert not leaked, f"doc={doc_idx} leaked forbidden tokens {leaked}: {sync_out!r}"
        if not is_truncated:
            unknown = emitted_tokens - allowed
            assert not unknown, f"doc={doc_idx} unknown tokens {unknown}: {sync_out!r}"

        _assert_table_invariants(sync_out)

        if head_mod is not None:
            head_out, _ = head_mod.gate_answer_text(doc, chunks, statement_gate=True)
            head_tokens = set(_QTOK_RE.findall(head_out))
            if head_tokens & forbidden:
                head_had_forbidden += 1
            extra_visible = emitted_tokens - head_tokens
            if extra_visible:
                newly_visible_vs_head += len(extra_visible)
                # Newly visible tokens on untruncated docs must never be forbidden
                assert not (extra_visible & forbidden)

    elapsed = time.perf_counter() - t0
    if head_mod is None:
        print(
            f"F-025 fuzz: 3460 docs in {elapsed:.2f}s | "
            "newly_visible_vs_head=skipped (git HEAD unavailable)"
        )
    else:
        print(
            f"F-025 fuzz: 3460 docs in {elapsed:.2f}s | "
            f"newly_visible_vs_head={newly_visible_vs_head} | "
            f"head_forbidden_docs={head_had_forbidden}"
        )
