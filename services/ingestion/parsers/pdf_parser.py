"""Section-aware PDF parser that strips TOC/cover/front-matter and preserves tables."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf

from ingestion.manifest import ManifestSource
from ingestion.models import ParsedBlock, SectionType

_TOC_LEADER_RE = re.compile(r"(?:\.{2,}|_{2,}|-{3,})\s*\d+\s*$")
_TOC_TRAILING_PAGE_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\s+)?[A-Za-z][^\n]{3,80}\s+\d{1,4}\s*$")
_HEADING_NUMBERED_RE = re.compile(r"^(?:\d+(?:\.\d+){0,3}|[IVXLC]+\.)\s+[A-Z][^\n]{2,90}$")
_DOSING_KEYWORDS = ("dose", "dosing", "dosage", "mg/day", "mg ", "egfr", "ml/min", "regimen")

_FRONT_MATTER_MARKERS = (
    "table of contents",
    "isbn ",
    "who library cataloguing",
    "all rights reserved",
    "published by",
    "acknowledgements",
    "acknowledgments",
    "list of tables",
    "list of figures",
    "list of abbreviations",
    "preface",
    "foreword",
    "printed in ",
)


def is_front_matter_or_toc_page(text: str, page_number: int) -> bool:
    """Detect Table of Contents, cover, copyright, preamble, or index pages."""
    stripped = text.strip()
    if len(stripped) < 60:
        return True

    lower = stripped.lower()
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not lines:
        return True

    # Explicit TOC / front-matter headings
    first_lines = " ".join(lines[:5]).lower()
    if "table of contents" in lower or first_lines.startswith("contents"):
        return True

    # Dot-leader TOC lines or dense page-number-terminated lines
    leader_hits = sum(1 for line in lines if _TOC_LEADER_RE.search(line))
    trailing_num_hits = sum(1 for line in lines if _TOC_TRAILING_PAGE_RE.match(line))
    if leader_hits >= 3 or (len(lines) >= 6 and trailing_num_hits >= max(4, len(lines) // 2)):
        return True

    # Early front-matter / cover / cataloguing / preface / abbreviations pages
    if page_number <= 12 and any(marker in lower for marker in _FRONT_MATTER_MARKERS):
        # Do not drop an actual recommendation section that happens to mention "table of contents"
        if not any(
            kw in lower
            for kw in ("recommendation", "contraindication", "metformin", "first-line", "mg/day")
        ):
            return True

    # Cover pages (only first 2 pages, short text, and no clinical guidance terms)
    if (
        page_number <= 2
        and len(lines) <= 6
        and len(stripped) < 300
        and not any(
            kw in lower
            for kw in ("recommendation", "contraindicated", "egfr", "metformin", "dosage")
        )
    ):
        return True

    # Back-of-book alphabetical index detection
    if first_lines.startswith("index") and trailing_num_hits >= 4:
        return True

    return False


def _looks_like_heading(line: str) -> bool:
    cleaned = " ".join(line.split())
    if len(cleaned) < 3 or len(cleaned) > 110:
        return False
    if cleaned.endswith(".") and not _HEADING_NUMBERED_RE.match(cleaned):
        return False
    if _HEADING_NUMBERED_RE.match(cleaned):
        return True
    if cleaned.isupper() and sum(c.isalpha() for c in cleaned) >= 4:
        return True
    return False


def _format_table_rows(rows: list[list[Any]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [" ".join(str(cell or "").split()) for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "| " + " | ".join(["---"] * col_count) + " |"]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _infer_pdf_section_type(section_title: str, text: str, *, is_table: bool) -> SectionType:
    combined = f"{section_title} {text}".lower()
    if is_table:
        return "dosing_table" if any(k in combined for k in _DOSING_KEYWORDS) else "table"
    if "contraindication" in combined:
        return "contraindications"
    if "boxed warning" in combined:
        return "boxed_warning"
    if "warning" in combined or "precaution" in combined:
        return "warnings"
    if "renal" in combined or "kidney" in combined or "egfr" in combined:
        return "renal_impairment"
    if "pregnan" in combined or "lactation" in combined:
        return "pregnancy"
    if "pediatric" in combined or "children" in combined:
        return "pediatric_use"
    return "narrative"


def parse_pdf_document(
    source: ManifestSource, pdf_path: Path
) -> tuple[list[ParsedBlock], list[int]]:
    """Parse a PDF into section-grouped narrative blocks and atomic table blocks."""
    doc = pymupdf.open(str(pdf_path))
    blocks: list[ParsedBlock] = []
    stripped_pages: list[int] = []
    current_section = source.title

    try:
        for page_index in range(len(doc)):
            page_num = page_index + 1
            page = doc[page_index]
            page_text = str(page.get_text("text") or "").strip()

            if is_front_matter_or_toc_page(page_text, page_num):
                stripped_pages.append(page_num)
                continue

            # Extract structured tables if detected on this page
            table_texts: list[str] = []
            try:
                finder = page.find_tables()
                for tbl in getattr(finder, "tables", []):
                    formatted = _format_table_rows(tbl.extract())
                    if formatted:
                        table_texts.append(formatted)
            except Exception:
                table_texts = []

            # Walk lines to track parent headings and group narrative paragraphs
            para_lines: list[str] = []
            for raw_line in page_text.splitlines():
                line = " ".join(raw_line.split())
                if not line:
                    continue
                if _looks_like_heading(line):
                    if para_lines:
                        joined = " ".join(para_lines)
                        if len(joined) >= 40:
                            blocks.append(
                                ParsedBlock(
                                    source_id=source.source_id,
                                    parent_section=current_section,
                                    section_type=_infer_pdf_section_type(
                                        current_section, joined, is_table=False
                                    ),
                                    is_atomic_table=False,
                                    page_number=page_num,
                                    text=joined,
                                )
                            )
                        para_lines = []
                    current_section = line
                else:
                    para_lines.append(line)

            if para_lines:
                joined = " ".join(para_lines)
                if len(joined) >= 40:
                    blocks.append(
                        ParsedBlock(
                            source_id=source.source_id,
                            parent_section=current_section,
                            section_type=_infer_pdf_section_type(
                                current_section, joined, is_table=False
                            ),
                            is_atomic_table=False,
                            page_number=page_num,
                            text=joined,
                        )
                    )

            for table_md in table_texts:
                blocks.append(
                    ParsedBlock(
                        source_id=source.source_id,
                        parent_section=f"{current_section} (Table)",
                        section_type=_infer_pdf_section_type(
                            current_section, table_md, is_table=True
                        ),
                        is_atomic_table=True,
                        page_number=page_num,
                        text=table_md,
                    )
                )
    finally:
        doc.close()

    return blocks, stripped_pages
