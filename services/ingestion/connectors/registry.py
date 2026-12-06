"""Connector implementations and registry mapping manifest entries to parsers."""

from __future__ import annotations

from pathlib import Path

from ingestion.connectors.base import BaseConnector
from ingestion.manifest import ManifestSource
from ingestion.models import ParsedBlock
from ingestion.parsers.drug_label_parser import parse_dailymed_source, parse_openfda_label
from ingestion.parsers.pdf_parser import parse_pdf_document
from ingestion.parsers.pmc_parser import parse_pmc_oa_json


class OpenFdaConnector(BaseConnector):
    source_kind = "openfda"

    def parse(self, source: ManifestSource, raw_path: Path) -> tuple[list[ParsedBlock], list[int]]:
        return parse_openfda_label(source, raw_path)


class DailyMedConnector(BaseConnector):
    source_kind = "dailymed"

    def parse(self, source: ManifestSource, raw_path: Path) -> tuple[list[ParsedBlock], list[int]]:
        return parse_dailymed_source(source, raw_path)


class PmcOpenAccessConnector(BaseConnector):
    source_kind = "pmc_oa"

    def parse(self, source: ManifestSource, raw_path: Path) -> tuple[list[ParsedBlock], list[int]]:
        return parse_pmc_oa_json(source, raw_path)


class GuidelinePdfConnector(BaseConnector):
    source_kind = "guideline_pdf"

    def parse(self, source: ManifestSource, raw_path: Path) -> tuple[list[ParsedBlock], list[int]]:
        return parse_pdf_document(source, raw_path)


def get_connector(source: ManifestSource) -> BaseConnector:
    """Resolve the appropriate connector for a manifest source."""
    sid = source.source_id.lower()
    org = source.source_org.lower()
    if sid.startswith("openfda") or "openfda" in org:
        return OpenFdaConnector()
    if sid.startswith("dailymed") or "dailymed" in org:
        return DailyMedConnector()
    if sid.startswith("pmc") or "europe pmc" in org or "pmc" in org:
        return PmcOpenAccessConnector()
    if source.local_path.lower().endswith(".pdf"):
        return GuidelinePdfConnector()
    raise ValueError(f"No connector registered for source_id='{source.source_id}'")
