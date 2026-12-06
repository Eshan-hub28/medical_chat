"""Parser for Europe PMC / PMC Open Access JSON with strict commercial-licence enforcement."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ingestion.fetch_starter_corpus import is_commercial_pmc_license
from ingestion.manifest import ManifestSource
from ingestion.models import ParsedBlock

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def parse_pmc_oa_json(
    source: ManifestSource, raw_path: Path
) -> tuple[list[ParsedBlock], list[int]]:
    """Parse Europe PMC OA JSON, discarding any non-commercial or unverified articles."""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    results = payload.get("resultList", {}).get("result", [])
    blocks: list[ParsedBlock] = []

    for article in results:
        article_license = article.get("license")
        if not is_commercial_pmc_license(article_license):
            # Strict Rule 12 defense-in-depth: never emit CC BY-NC or unverified PMC records
            continue

        title = " ".join(str(article.get("title") or "").split())
        abstract = _HTML_TAG_RE.sub(" ", str(article.get("abstractText") or ""))
        abstract = " ".join(abstract.split())
        pmcid = str(article.get("pmcid") or article.get("id") or "unknown")
        journal = str(article.get("journalTitle") or "PMC Open Access")
        pub_year = str(article.get("pubYear") or source.year)

        body_parts = [
            f"Title: {title}.",
            f"PMCID: {pmcid}; Journal: {journal} ({pub_year}); License: {article_license}.",
        ]
        if abstract:
            body_parts.append(f"Abstract: {abstract}")

        combined = " ".join(body_parts).strip()
        if len(combined) >= 40:
            blocks.append(
                ParsedBlock(
                    source_id=source.source_id,
                    parent_section=f"{pmcid}: {title[:90]}",
                    section_type="abstract",
                    is_atomic_table=False,
                    text=combined,
                )
            )

    return blocks, []
