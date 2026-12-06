"""CLI entrypoint for DocPedia licence-gated Bronze -> Silver -> Gold -> pgvector pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ingestion.chunker import chunk_silver_document
from ingestion.connectors.registry import get_connector
from ingestion.db import connect_pg, ensure_schema, resolve_database_url, upsert_sources_and_chunks
from ingestion.embedder import BedrockTitanEmbedder, Embedder
from ingestion.manifest import (
    BlockedSource,
    IngestionMode,
    ManifestSource,
    filter_manifest_sources,
    load_and_validate_manifest,
)
from ingestion.models import ChunkRecord
from ingestion.quality_gates import QualityReport, apply_quality_gates

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("docpedia.ingestion.cli")


class IngestionRunSummary(BaseModel):
    """Structured summary emitted by `python -m ingestion.cli`."""

    mode: IngestionMode
    dry_run: bool
    index_version: str
    total_manifest_sources: int
    allowed_sources: list[str] = Field(default_factory=list)
    blocked_sources: list[BlockedSource] = Field(default_factory=list)
    silver_files_written: int = 0
    gold_files_written: int = 0
    db_sources_upserted: int = 0
    db_chunks_upserted: int = 0
    quality_report: QualityReport


def run_ingestion_pipeline(
    *,
    manifest_path: Path,
    repo_root: Path,
    mode: IngestionMode = "commercial",
    dry_run: bool = False,
    skip_db: bool = False,
    index_version: str | None = None,
    database_url: str | None = None,
    embedder: Embedder | None = None,
    as_of_date: date | None = None,
) -> IngestionRunSummary:
    """Validate manifest, apply licence gate, run Bronze->Silver->Gold, and load pgvector."""
    resolved_version = index_version or f"v1-{date.today().strftime('%Y%m%d')}"
    manifest = load_and_validate_manifest(manifest_path)
    allowed, blocked = filter_manifest_sources(manifest, mode=mode)

    parsed_root = repo_root / "data" / "parsed"
    silver_dir = parsed_root / "silver"
    gold_dir = parsed_root / "gold"
    cache_path = parsed_root / "cache" / "titan_v2_embeddings.sqlite"

    all_raw_chunks: list[ChunkRecord] = []
    processed_sources: list[ManifestSource] = []
    silver_written = 0

    for src in allowed:
        connector = get_connector(src)
        silver_doc = connector.run(
            src,
            repo_root=repo_root,
            silver_dir=silver_dir,
            mode=mode,
            index_version=resolved_version,
            write_silver=True,
        )
        silver_written += 1
        processed_sources.append(src)
        doc_chunks = chunk_silver_document(silver_doc, as_of_date=as_of_date)
        all_raw_chunks.extend(doc_chunks)

    clean_chunks, quality_report = apply_quality_gates(all_raw_chunks, mode=mode)

    # Group Gold chunks per source and write Gold JSON artifacts
    chunks_by_source: dict[str, list[dict[str, Any]]] = {}
    for ch in clean_chunks:
        chunks_by_source.setdefault(ch.source_id, []).append(ch.model_dump())

    gold_dir.mkdir(parents=True, exist_ok=True)
    gold_written = 0
    for src in processed_sources:
        out_path = gold_dir / f"{src.source_id}.json"
        out_path.write_text(
            json.dumps(
                {
                    "source_id": src.source_id,
                    "index_version": resolved_version,
                    "chunk_count": len(chunks_by_source.get(src.source_id, [])),
                    "chunks": chunks_by_source.get(src.source_id, []),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        gold_written += 1

    report_path = parsed_root / "quality_report.json"
    report_path.write_text(quality_report.model_dump_json(indent=2), encoding="utf-8")

    db_sources_count = 0
    db_chunks_count = 0

    if not dry_run and not skip_db and clean_chunks:
        active_embedder = embedder or BedrockTitanEmbedder(cache_path=cache_path)
        vectors = active_embedder.embed_texts([c.text for c in clean_chunks])
        conn = connect_pg(resolve_database_url(database_url))
        try:
            ensure_schema(conn)
            db_sources_count, db_chunks_count = upsert_sources_and_chunks(
                conn,
                sources=processed_sources,
                chunks=clean_chunks,
                embeddings=vectors,
                index_version=resolved_version,
            )
        finally:
            conn.close()

    return IngestionRunSummary(
        mode=mode,
        dry_run=dry_run,
        index_version=resolved_version,
        total_manifest_sources=len(manifest.sources),
        allowed_sources=[s.source_id for s in allowed],
        blocked_sources=blocked,
        silver_files_written=silver_written,
        gold_files_written=gold_written,
        db_sources_upserted=db_sources_count,
        db_chunks_upserted=db_chunks_count,
        quality_report=quality_report,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ingestion.cli",
        description="DocPedia licence-gated medical corpus ingestion pipeline.",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifest.json",
        help="Path to manifest JSON (default: data/manifest.json)",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root directory resolving manifest local_path entries",
    )
    parser.add_argument(
        "--mode",
        choices=["commercial", "dev-hold"],
        default="commercial",
        help="commercial (default, skips hold items) or dev-hold (includes local ICMR/WHO PDFs)",
    )
    parser.add_argument(
        "--include-dev-hold",
        action="store_true",
        help="Alias for --mode dev-hold (non-commercial local dev accuracy testing only)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, parse Bronze->Silver->Gold, run quality gates; skip Bedrock & DB",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Skip PostgreSQL upsert step",
    )
    parser.add_argument("--index-version", default=None)
    parser.add_argument("--database-url", default=None)

    args = parser.parse_args(argv)
    effective_mode: IngestionMode = "dev-hold" if args.include_dev_hold else args.mode

    repo_root = Path(args.repo_root).resolve()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path

    summary = run_ingestion_pipeline(
        manifest_path=manifest_path,
        repo_root=repo_root,
        mode=effective_mode,
        dry_run=args.dry_run,
        skip_db=args.skip_db,
        index_version=args.index_version,
        database_url=args.database_url,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
