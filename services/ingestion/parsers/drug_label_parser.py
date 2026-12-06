"""Structured parsers for openFDA drug label JSON and DailyMed SPL XML/JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lxml import etree, html

from ingestion.manifest import ManifestSource
from ingestion.models import ParsedBlock, SectionType

TARGET_OPENFDA_SECTIONS: tuple[tuple[str, str, SectionType], ...] = (
    ("boxed_warning", "Boxed Warning", "boxed_warning"),
    ("contraindications", "Contraindications", "contraindications"),
    ("warnings_and_cautions", "Warnings and Precautions", "warnings"),
    ("warnings", "Warnings", "warnings"),
    ("dosage_and_administration", "Dosage and Administration", "dosing_table"),
    ("indications_and_usage", "Indications and Usage", "indications"),
    ("renal_impairment", "Renal Impairment", "renal_impairment"),
    ("hepatic_impairment", "Hepatic Impairment", "hepatic_impairment"),
    ("pregnancy", "Pregnancy", "pregnancy"),
    ("pediatric_use", "Pediatric Use", "pediatric_use"),
    ("drug_interactions", "Drug Interactions", "interactions"),
)

_POPULATION_FALLBACK_KEYS: tuple[tuple[str, str, SectionType], ...] = (
    ("use_in_specific_populations", "Use in Specific Populations", "warnings"),
)


def _html_table_to_markdown(raw_html: str) -> list[str]:
    """Parse HTML <table> elements cleanly into atomic Markdown tables."""
    try:
        doc = html.fromstring(raw_html)
    except Exception:
        return []

    tables_out: list[str] = []
    for tbl in doc.xpath(".//table"):
        rows_data: list[list[str]] = []
        for tr in tbl.xpath(".//tr"):
            cells = [" ".join(cell.text_content().split()) for cell in tr.xpath("./th|./td")]
            if any(cells):
                rows_data.append(cells)
        if not rows_data:
            continue
        col_count = max(len(r) for r in rows_data)
        padded = [r + [""] * (col_count - len(r)) for r in rows_data]
        md_lines = [
            "| " + " | ".join(padded[0]) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for row in padded[1:]:
            md_lines.append("| " + " | ".join(row) + " |")
        tables_out.append("\n".join(md_lines))
    return tables_out


def _extract_population_subsections(
    source_id: str, label: dict[str, Any], already_present: set[str]
) -> list[ParsedBlock]:
    """Extract renal/hepatic/pregnancy/pediatric blocks from specific populations."""
    blocks: list[ParsedBlock] = []
    raw_vals = label.get("use_in_specific_populations", [])
    if not raw_vals:
        return blocks
    full_text = " ".join(str(v) for v in raw_vals if v).strip()
    if not full_text:
        return blocks

    checks: tuple[tuple[str, str, SectionType, tuple[str, ...]], ...] = (
        (
            "renal_impairment",
            "Renal Impairment (Specific Populations)",
            "renal_impairment",
            ("8.6 renal", "renal impairment"),
        ),
        (
            "hepatic_impairment",
            "Hepatic Impairment (Specific Populations)",
            "hepatic_impairment",
            ("8.7 hepatic", "hepatic impairment"),
        ),
        (
            "pregnancy",
            "Pregnancy (Specific Populations)",
            "pregnancy",
            ("8.1 pregnancy", "pregnancy"),
        ),
        (
            "pediatric_use",
            "Pediatric Use (Specific Populations)",
            "pediatric_use",
            ("8.4 pediatric", "pediatric use"),
        ),
    )
    lower = full_text.lower()
    matched_any = False
    for key, heading, sec_type, needles in checks:
        if key in already_present:
            continue
        for needle in needles:
            idx = lower.find(needle)
            if idx != -1:
                snippet = full_text[idx : idx + 2200].strip()
                if len(snippet) >= 40:
                    blocks.append(
                        ParsedBlock(
                            source_id=source_id,
                            parent_section=heading,
                            section_type=sec_type,
                            is_atomic_table=False,
                            text=snippet,
                        )
                    )
                    matched_any = True
                break

    if not matched_any:
        blocks.append(
            ParsedBlock(
                source_id=source_id,
                parent_section="Use in Specific Populations",
                section_type="warnings",
                is_atomic_table=False,
                text=full_text,
            )
        )
    return blocks


def parse_openfda_label(
    source: ManifestSource, raw_path: Path
) -> tuple[list[ParsedBlock], list[int]]:
    """Parse an openFDA drug label JSON file without blind truncation."""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not results:
        return [], []

    blocks: list[ParsedBlock] = []
    for label in results:
        present_keys: set[str] = set()
        for field_key, heading, sec_type in TARGET_OPENFDA_SECTIONS:
            vals = label.get(field_key, [])
            if vals:
                present_keys.add(field_key)
                text = " ".join(" ".join(str(v).split()) for v in vals if v).strip()
                if text:
                    blocks.append(
                        ParsedBlock(
                            source_id=source.source_id,
                            parent_section=heading,
                            section_type=sec_type,
                            is_atomic_table=False,
                            text=text,
                        )
                    )

            # Extract companion HTML tables (e.g. dosage_and_administration_table) atomically
            table_vals = label.get(f"{field_key}_table", [])
            for raw_html in table_vals:
                for table_md in _html_table_to_markdown(str(raw_html)):
                    blocks.append(
                        ParsedBlock(
                            source_id=source.source_id,
                            parent_section=f"{heading} (Dosing/Reference Table)",
                            section_type=(
                                "dosing_table"
                                if field_key
                                in (
                                    "dosage_and_administration",
                                    "renal_impairment",
                                    "hepatic_impairment",
                                )
                                else "table"
                            ),
                            is_atomic_table=True,
                            text=table_md,
                        )
                    )

        blocks.extend(_extract_population_subsections(source.source_id, label, present_keys))

    return blocks, []


def _classify_spl_section(title: str) -> SectionType:
    lower = title.lower()
    if "boxed warning" in lower:
        return "boxed_warning"
    if "contraindication" in lower:
        return "contraindications"
    if "dosage" in lower or "administration" in lower:
        return "dosing_table"
    if "renal" in lower:
        return "renal_impairment"
    if "hepatic" in lower:
        return "hepatic_impairment"
    if "pregnancy" in lower or "lactation" in lower:
        return "pregnancy"
    if "pediatric" in lower:
        return "pediatric_use"
    if "interaction" in lower:
        return "interactions"
    if "indication" in lower:
        return "indications"
    if "warning" in lower or "precaution" in lower:
        return "warnings"
    return "narrative"


def parse_dailymed_xml(
    source: ManifestSource, raw_path: Path
) -> tuple[list[ParsedBlock], list[int]]:
    """Parse an HL7 SPL XML file from DailyMed preserving headings and atomic tables."""
    root = etree.fromstring(raw_path.read_bytes())
    blocks: list[ParsedBlock] = []

    # Strip namespace prefixes uniformly for HL7 SPL XML traversal
    for elem in root.iter():
        if isinstance(elem.tag, str) and "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]

    for section in root.xpath(".//section"):
        title_el = section.find("title")
        heading = " ".join(title_el.itertext()).strip() if title_el is not None else source.title
        heading = " ".join(heading.split()) or source.title
        sec_type = _classify_spl_section(heading)

        text_el = section.find("text")
        if text_el is None:
            continue

        # Extract tables inside <text> atomically
        for tbl in text_el.xpath(".//table"):
            rows_data: list[list[str]] = []
            for tr in tbl.xpath(".//tr"):
                cells = [" ".join(c.itertext()).strip() for c in tr.xpath("./th|./td")]
                cells = [" ".join(c.split()) for c in cells]
                if any(cells):
                    rows_data.append(cells)
            if rows_data:
                col_count = max(len(r) for r in rows_data)
                padded = [r + [""] * (col_count - len(r)) for r in rows_data]
                md = "\n".join(
                    [
                        "| " + " | ".join(padded[0]) + " |",
                        "| " + " | ".join(["---"] * col_count) + " |",
                        *("| " + " | ".join(r) + " |" for r in padded[1:]),
                    ]
                )
                blocks.append(
                    ParsedBlock(
                        source_id=source.source_id,
                        parent_section=f"{heading} (Table)",
                        section_type="dosing_table" if sec_type == "dosing_table" else "table",
                        is_atomic_table=True,
                        text=md,
                    )
                )

        # Extract non-table narrative text from <paragraph> / <item> or <text>
        para_parts: list[str] = []
        for child in text_el:
            if child.tag == "table":
                continue
            txt = " ".join(" ".join(child.itertext()).split())
            if txt:
                para_parts.append(txt)
        narrative = " ".join(para_parts).strip()
        if len(narrative) >= 30:
            blocks.append(
                ParsedBlock(
                    source_id=source.source_id,
                    parent_section=heading,
                    section_type=sec_type,
                    is_atomic_table=False,
                    text=narrative,
                )
            )

    return blocks, []


def parse_dailymed_source(
    source: ManifestSource, raw_path: Path
) -> tuple[list[ParsedBlock], list[int]]:
    """Parse either DailyMed HL7 SPL XML or DailyMed SPL listing JSON."""
    if raw_path.suffix.lower() == ".xml":
        return parse_dailymed_xml(source, raw_path)

    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    items = payload.get("data", [])
    blocks: list[ParsedBlock] = []
    for item in items:
        setid = item.get("setid", "")
        title = item.get("title", source.title)
        published = item.get("published_date", "unknown")
        spl_ver = item.get("spl_version", "unknown")
        summary = (
            f"DailyMed SPL entry: {title}. SetID: {setid}. "
            f"SPL version: {spl_ver}, published: {published}."
        )
        blocks.append(
            ParsedBlock(
                source_id=source.source_id,
                parent_section=f"DailyMed SPL Metadata ({setid})",
                section_type="narrative",
                is_atomic_table=False,
                text=summary,
            )
        )
    return blocks, []
