"""Base connector implementing fetch/verify/parse/tag/log with Rule 12 licence gate."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from ingestion.manifest import IngestionMode, ManifestSource, compute_sha256
from ingestion.models import ParsedBlock, SilverDocument

logger = logging.getLogger("docpedia.ingestion")


class LicenseGateError(PermissionError):
    """Raised when a connector attempts to ingest a blocked or non-commercial source."""


class ChecksumMismatchError(ValueError):
    """Raised when a local Bronze file SHA-256 does not match the manifest."""


class BaseConnector(ABC):
    """Base connector for Bronze -> Silver ingestion."""

    source_kind: str = "generic"

    def enforce_licence(self, source: ManifestSource, mode: IngestionMode) -> None:
        """Refuse non-commercial or hold sources in commercial mode (Rule 12)."""
        ident = f"{source.source_id} {source.source_org} {source.license}".lower()
        if "ddinter" in ident:
            raise LicenseGateError(f"Source '{source.source_id}' is permanently blocked (DDInter).")
        if mode == "commercial" and (
            not source.commercial_use or source.license_status != "allowed"
        ):
            raise LicenseGateError(
                f"Source '{source.source_id}' blocked in commercial mode "
                f"(commercial_use={source.commercial_use}, license_status={source.license_status})."
            )

    def verify_checksum(self, source: ManifestSource, raw_path: Path) -> bool:
        """Verify local Bronze file exists and matches manifest SHA-256."""
        if not raw_path.exists():
            raise FileNotFoundError(f"Bronze file missing: {raw_path}")
        actual = compute_sha256(raw_path)
        if actual != source.sha256:
            raise ChecksumMismatchError(
                f"Checksum mismatch for {source.source_id}: expected {source.sha256}, got {actual}"
            )
        return True

    @abstractmethod
    def parse(self, source: ManifestSource, raw_path: Path) -> tuple[list[ParsedBlock], list[int]]:
        """Parse Bronze file into structured Silver blocks and stripped page numbers."""

    def run(
        self,
        source: ManifestSource,
        *,
        repo_root: Path,
        silver_dir: Path,
        mode: IngestionMode,
        index_version: str,
        write_silver: bool = True,
    ) -> SilverDocument:
        """Execute licence gate, checksum verify, parse, tag, and write Silver JSON."""
        self.enforce_licence(source, mode)
        raw_path = repo_root / source.local_path
        checksum_ok = self.verify_checksum(source, raw_path)
        blocks, stripped_pages = self.parse(source, raw_path)

        silver_doc = SilverDocument(
            source=source,
            index_version=index_version,
            checksum_verified=checksum_ok,
            stripped_pages=stripped_pages,
            blocks=blocks,
        )

        if write_silver:
            silver_dir.mkdir(parents=True, exist_ok=True)
            out_file = silver_dir / f"{source.source_id}.json"
            out_file.write_text(silver_doc.model_dump_json(indent=2), encoding="utf-8")

        logger.info(
            "Parsed source_id=%s org=%s blocks=%d stripped_pages=%d",
            source.source_id,
            source.source_org,
            len(blocks),
            len(stripped_pages),
        )
        return silver_doc
