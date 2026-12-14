"""Offline pytest suite for DocPedia Phase 1 ingestion, licence gates, and hybrid diversity."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from ingestion.chunker import chunk_silver_document
from ingestion.cli import run_ingestion_pipeline
from ingestion.connectors.base import LicenseGateError
from ingestion.connectors.registry import OpenFdaConnector, get_connector
from ingestion.embedder import DeterministicTestEmbedder
from ingestion.fetch_starter_corpus import filter_commercial_pmc_results, is_commercial_pmc_license
from ingestion.manifest import (
    Manifest,
    ManifestSource,
    compute_sha256,
    filter_manifest_sources,
    load_and_validate_manifest,
)
from ingestion.models import ChunkRecord, SilverDocument
from ingestion.parsers.drug_label_parser import parse_dailymed_xml, parse_openfda_label
from ingestion.parsers.pmc_parser import parse_pmc_oa_json
from ingestion.quality_gates import apply_quality_gates
from ingestion.verify_retrieval import score_and_rank_in_memory
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sample_source(**overrides) -> ManifestSource:
    base = {
        "source_id": "openfda-sample",
        "source_org": "openFDA",
        "title": "Sample Drug Label",
        "specialty": "Drug Safety",
        "region": "US",
        "year": 2026,
        "evidence_grade": "Regulatory Drug Label",
        "evidence_tier": 3,
        "license": "CC0 / Public Domain",
        "commercial_use": True,
        "license_status": "allowed",
        "refresh_schedule": "weekly",
        "owner": "clinical-data-eng",
        "source_url": "https://api.fda.gov/drug/label.json",
        "retrieved_date": "2026-12-04",
        "review_by_date": "2027-12-04",
        "local_path": "data/raw/openfda/metformin.json",
        "sha256": "a" * 64,
    }
    base.update(overrides)
    return ManifestSource.model_validate(base)


def test_real_manifest_validates_and_commercial_gate_blocks_hold_sources() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    manifest = load_and_validate_manifest(manifest_path)

    allowed_comm, blocked_comm = filter_manifest_sources(manifest, mode="commercial")
    allowed_ids = {s.source_id for s in allowed_comm}
    blocked_ids = {b.source_id for b in blocked_comm}

    assert "openfda-metformin" in allowed_ids
    assert "dailymed-metformin" in allowed_ids
    assert "pmc-oa-starter-reviews" in allowed_ids
    assert any(sid.startswith("icmr-") for sid in blocked_ids)
    assert any(sid.startswith("who-") for sid in blocked_ids)
    assert all(s.commercial_use and s.license_status == "allowed" for s in allowed_comm)

    # Even in dev-hold mode, DDInter must remain permanently blocked
    ddinter = _sample_source(
        source_id="ddinter-interactions",
        source_org="DDInter",
        license="CC BY-NC-SA 4.0",
        commercial_use=False,
        license_status="hold",
    )
    m_with_ddinter = Manifest(generated_on=date(2026, 12, 6), sources=[ddinter])
    allowed_dev, blocked_dev = filter_manifest_sources(m_with_ddinter, mode="dev-hold")
    assert allowed_dev == []
    assert len(blocked_dev) == 1
    assert "DDInter" in blocked_dev[0].reason


def test_manifest_rejects_missing_license_or_inconsistent_commercial_flag() -> None:
    with pytest.raises(ValidationError):
        _sample_source(license=" ")

    with pytest.raises(ValidationError):
        _sample_source(commercial_use=True, license="CC BY-NC 4.0")

    with pytest.raises(ValidationError):
        _sample_source(commercial_use=False, license_status="allowed")

    hold_src = _sample_source(
        source_id="who-hold-test",
        source_org="WHO",
        license="CC BY-NC-SA 3.0 IGO",
        commercial_use=False,
        license_status="hold",
    )
    connector = OpenFdaConnector()
    with pytest.raises(LicenseGateError):
        connector.enforce_licence(hold_src, mode="commercial")


def test_zero_cc_by_nc_pmc_leakage(tmp_path: Path) -> None:
    assert is_commercial_pmc_license("cc0") is True
    assert is_commercial_pmc_license("CC BY") is True
    assert is_commercial_pmc_license("CC BY-SA 4.0") is True
    assert is_commercial_pmc_license("CC BY-ND 4.0") is True
    assert is_commercial_pmc_license("CC BY-NC") is False
    assert is_commercial_pmc_license("cc by-nc-sa") is False
    assert is_commercial_pmc_license("CC BY-NC-ND 4.0") is False
    assert is_commercial_pmc_license(None) is False

    payload = {
        "resultList": {
            "result": [
                {
                    "id": "1",
                    "pmcid": "PMC1001",
                    "title": "Metformin Renal Outcomes Review",
                    "journalTitle": "BMC Med",
                    "pubYear": "2025",
                    "license": "cc by",
                    "abstractText": (
                        "Systematic review evaluating metformin safety in mild renal impairment."
                    ),
                },
                {
                    "id": "2",
                    "pmcid": "PMC1002",
                    "title": "Non-Commercial Study Excluded",
                    "journalTitle": "Example J",
                    "pubYear": "2025",
                    "license": "cc by-nc",
                    "abstractText": "Should never enter commercial silver or gold output.",
                },
                {
                    "id": "3",
                    "pmcid": "PMC1003",
                    "title": "Missing License Excluded",
                    "journalTitle": "Example J",
                    "pubYear": "2025",
                    "abstractText": "Missing license must also be excluded.",
                },
            ]
        }
    }
    filtered = filter_commercial_pmc_results(payload)
    assert len(filtered["resultList"]["result"]) == 1
    assert filtered["resultList"]["result"][0]["pmcid"] == "PMC1001"
    assert filtered["excluded_non_commercial_count"] == 2

    raw_file = tmp_path / "pmc.json"
    raw_file.write_text(json.dumps(payload), encoding="utf-8")
    src = _sample_source(
        source_id="pmc-test",
        source_org="Europe PMC / PMC Open Access",
        evidence_tier=1,
        local_path="pmc.json",
        sha256=compute_sha256(raw_file),
    )
    blocks, _ = parse_pmc_oa_json(src, raw_file)
    assert len(blocks) == 1
    assert "PMC1001" in blocks[0].text
    assert "PMC1002" not in blocks[0].text
    assert "PMC1003" not in blocks[0].text


def test_pdf_parser_strips_toc_and_cover_pages_preserving_headings_and_tables(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "guideline.pdf"
    doc = pymupdf.open()

    # Page 1: short cover page -> stripped
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Clinical Diabetes Guideline\n2026 Edition")

    # Page 2: Table of Contents with dot leaders -> stripped
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Table of Contents\n"
        "1. Introduction ..................... 3\n"
        "2. Metformin Dosing ................. 5\n"
        "3. Renal Contraindications .......... 8\n"
        "4. Follow-up Monitoring ............. 12\n",
    )

    # Page 3: Real clinical content with numbered heading + table-like grid -> kept
    p3 = doc.new_page()
    p3.insert_text(
        (72, 72),
        "2.1 METFORMIN RENAL DOSING\n"
        "Assess eGFR before initiating metformin therapy in type 2 diabetes.\n"
        "Metformin is contraindicated when eGFR is below 30 mL/min/1.73 m2 due to lactic "
        "acidosis risk.",
    )
    doc.save(str(pdf_path))
    doc.close()

    src = _sample_source(
        source_id="icmr-synthetic",
        source_org="ICMR",
        region="India",
        year=2018,
        review_by_date="2023-12-31",
        commercial_use=False,
        license="ICMR Free-to-Read (Hold)",
        license_status="hold",
        local_path="guideline.pdf",
        sha256=compute_sha256(pdf_path),
    )
    connector = get_connector(src)
    silver = connector.run(
        src,
        repo_root=tmp_path,
        silver_dir=tmp_path / "silver",
        mode="dev-hold",
        index_version="v1-test",
        write_silver=False,
    )

    assert silver.stripped_pages == [1, 2]
    assert len(silver.blocks) == 1
    assert silver.blocks[0].parent_section == "2.1 METFORMIN RENAL DOSING"
    assert "Table of Contents" not in silver.blocks[0].text

    # Freshness flags for 2018 guideline
    chunks = chunk_silver_document(silver, as_of_date=date(2026, 12, 6))
    assert len(chunks) == 1
    assert chunks[0].needs_freshness_review is True
    assert chunks[0].is_expired is True
    assert chunks[0].year == 2018


def test_openfda_full_extraction_and_atomic_dailymed_dosing_table(tmp_path: Path) -> None:
    # Verify real openFDA Metformin JSON parses full sections without 1800-char truncation
    metformin_path = REPO_ROOT / "data" / "raw" / "openfda" / "metformin.json"
    if metformin_path.exists():
        src = _sample_source(
            source_id="openfda-metformin",
            local_path="data/raw/openfda/metformin.json",
            sha256=compute_sha256(metformin_path),
        )
        blocks, _ = parse_openfda_label(src, metformin_path)
        section_types = {b.section_type for b in blocks}
        assert "boxed_warning" in section_types
        assert "contraindications" in section_types
        assert "dosing_table" in section_types
        assert any(len(b.text) > 1800 for b in blocks)

    # Verify DailyMed SPL XML dosing table is NEVER split in half even if > max_chars
    rows = "\n".join(
        f"<tr><td>eGFR {30 + i}-{35 + i} mL/min</td>"
        f"<td>Start {250 + i * 50} mg once daily; max 1000 mg/day</td></tr>"
        for i in range(18)
    )
    spl_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <document xmlns="urn:hl7-org:v3">
      <component><structuredBody><component><section>
        <title>2 DOSAGE AND ADMINISTRATION</title>
        <text>
          <paragraph>Adjust metformin dosage based on renal eGFR.</paragraph>
          <table>
            <tr><th>Renal Function (eGFR)</th><th>Recommended Metformin Regimen</th></tr>
            {rows}
          </table>
        </text>
      </section></component></structuredBody></component>
    </document>
    """
    xml_path = tmp_path / "metformin_spl.xml"
    xml_path.write_text(spl_xml, encoding="utf-8")
    xml_src = _sample_source(
        source_id="dailymed-metformin-xml",
        source_org="DailyMed (NLM)",
        local_path="metformin_spl.xml",
        sha256=compute_sha256(xml_path),
    )
    blocks, _ = parse_dailymed_xml(xml_src, xml_path)
    table_blocks = [b for b in blocks if b.is_atomic_table]
    assert len(table_blocks) == 1
    assert len(table_blocks[0].text) > 800

    silver = SilverDocument(
        source=xml_src,
        index_version="v1-test",
        checksum_verified=True,
        blocks=blocks,
    )
    # Use small max_chars to prove narrative splits while atomic dosing table stays in 1 chunk
    chunks = chunk_silver_document(
        silver, max_chars=400, overlap_chars=50, as_of_date=date(2026, 12, 6)
    )
    table_chunks = [
        c for c in chunks if c.section_type == "dosing_table" and "| Renal Function" in c.text
    ]
    assert len(table_chunks) == 1
    assert "eGFR 30-35 mL/min" in table_chunks[0].text
    assert "eGFR 47-52 mL/min" in table_chunks[0].text


def test_quality_gates_dedup_broken_text_and_license_blocking() -> None:
    base_kwargs = {
        "source_id": "openfda-metformin",
        "source_org": "openFDA",
        "title": "FDA Drug Label: Metformin",
        "specialty": "Drug Safety",
        "region": "US",
        "year": 2026,
        "evidence_tier": 3,
        "evidence_grade": "Regulatory Drug Label",
        "topic_key": "metformin_label_safety",
        "direction": "contraindicated_if_egfr_below_30",
        "license": "CC0 / Public Domain",
        "commercial_use": True,
        "source_url": "https://api.fda.gov/drug/label.json",
        "parent_section": "Contraindications",
        "section_type": "contraindications",
        "review_by_date": "2027-12-04",
        "needs_freshness_review": False,
        "is_expired": False,
        "index_version": "v1-test",
    }
    valid_text = (
        "[Contraindications] Metformin is contraindicated in patients with "
        "eGFR below 30 mL/min/1.73 m2."
    )
    c1 = ChunkRecord(chunk_id="c1", content_hash="h1", text=valid_text, **base_kwargs)
    c_dup = ChunkRecord(chunk_id="c2", content_hash="h1", text=valid_text, **base_kwargs)
    c_short = ChunkRecord(chunk_id="c3", content_hash="h3", text="Too short", **base_kwargs)
    c_broken = ChunkRecord(
        chunk_id="c4",
        content_hash="h4",
        text="\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd broken ocr stream 12345 67890 !!!!",
        **base_kwargs,
    )
    c_hold = ChunkRecord(
        chunk_id="c5",
        content_hash="h5",
        text=valid_text,
        **{**base_kwargs, "commercial_use": False},
    )

    clean, report = apply_quality_gates([c1, c_dup, c_short, c_broken, c_hold], mode="commercial")
    assert len(clean) == 1
    assert report.accepted_chunks == 1
    assert report.duplicates_removed == 1
    assert report.broken_text_rejected == 2
    assert report.license_blocked == 1


def test_hybrid_diversity_ranking_prevents_guideline_crowding_out_drug_labels() -> None:
    embedder = DeterministicTestEmbedder()
    chunks: list[ChunkRecord] = []

    # 12 ICMR guideline chunks matching Metformin + Type 2 Diabetes
    for i in range(12):
        chunks.append(
            ChunkRecord(
                chunk_id=f"icmr-c{i}",
                content_hash=f"icmr-h{i}",
                source_id="icmr-t2d-2018",
                source_org="ICMR",
                title="ICMR Type 2 Diabetes Guidelines (2018)",
                specialty="Diabetology",
                region="India",
                year=2018,
                evidence_tier=3,
                evidence_grade="National Guideline (India)",
                topic_key="t2d_metformin",
                direction="first_line",
                license="ICMR Free-to-Read (Hold)",
                commercial_use=False,
                source_url="https://www.icmr.gov.in/",
                parent_section=f"Section {i} Metformin Management",
                section_type="narrative",
                review_by_date="2023-12-31",
                needs_freshness_review=True,
                is_expired=True,
                index_version="v1-test",
                text=(
                    f"[Section {i} Metformin Management] Metformin is the recommended first-line "
                    "oral agent for type 2 diabetes in India with renal assessment."
                ),
            )
        )

    # 3 openFDA Metformin renal contraindication chunks
    for i in range(3):
        chunks.append(
            ChunkRecord(
                chunk_id=f"fda-c{i}",
                content_hash=f"fda-h{i}",
                source_id="openfda-metformin",
                source_org="openFDA",
                title="FDA Drug Label: Metformin",
                specialty="Drug Safety",
                region="US",
                year=2026,
                evidence_tier=3,
                evidence_grade="Regulatory Drug Label",
                topic_key="metformin_label_safety",
                direction="contraindicated_if_egfr_below_30",
                license="CC0 / Public Domain",
                commercial_use=True,
                source_url="https://api.fda.gov/",
                parent_section="Contraindications & Lactic Acidosis",
                section_type="contraindications",
                review_by_date="2027-12-04",
                needs_freshness_review=False,
                is_expired=False,
                index_version="v1-test",
                text=(
                    "[Contraindications] Metformin is contraindicated in severe renal impairment "
                    "(eGFR below 30 mL/min/1.73 m2) due to metformin-associated lactic acidosis."
                ),
            )
        )

    # 2 Europe PMC Tier-1 systematic review chunks
    for i in range(2):
        chunks.append(
            ChunkRecord(
                chunk_id=f"pmc-c{i}",
                content_hash=f"pmc-h{i}",
                source_id="pmc-oa-metformin",
                source_org="Europe PMC / PMC Open Access",
                title="Systematic Review of Metformin in CKD",
                specialty="Nephrology / Diabetology",
                region="Global",
                year=2025,
                evidence_tier=1,
                evidence_grade="Systematic Review",
                topic_key="metformin_ckd_review",
                direction="dose_reduce_egfr_30_45",
                license="CC BY",
                commercial_use=True,
                source_url="https://europepmc.org/",
                parent_section="Renal Safety Findings",
                section_type="abstract",
                review_by_date="2027-12-04",
                needs_freshness_review=False,
                is_expired=False,
                index_version="v1-test",
                text=(
                    "[Renal Safety Findings] Systematic review confirms metformin dosing limits "
                    "and lactic acidosis vigilance for eGFR 30 to 45 mL/min/1.73 m2."
                ),
            )
        )

    results = score_and_rank_in_memory(
        chunks,
        query_text="Metformin renal contraindications eGFR lactic acidosis type 2 diabetes",
        embedder=embedder,
        candidate_limit=25,
        final_limit=6,
        max_per_source_org=2,
    )

    assert len(results) == 6
    orgs = {r["source_org"] for r in results}
    assert "openFDA" in orgs
    assert "ICMR" in orgs
    assert "Europe PMC / PMC Open Access" in orgs
    # Evidence-tier ordering: Tier 1 systematic reviews must appear before Tier 3 guidelines/labels
    tiers = [r["evidence_tier"] for r in results]
    assert tiers == sorted(tiers)
    assert tiers[0] == 1


def test_cli_dry_run_commercial_blocks_hold_and_produces_quality_report(tmp_path: Path) -> None:
    # Run pipeline against temp manifest containing real openFDA JSON and a hold PDF
    fda_sample = REPO_ROOT / "data" / "raw" / "openfda" / "metformin.json"
    if not fda_sample.exists():
        pytest.skip("data/raw/openfda/metformin.json not present")

    (tmp_path / "data" / "raw" / "openfda").mkdir(parents=True)
    target_fda = tmp_path / "data" / "raw" / "openfda" / "metformin.json"
    target_fda.write_bytes(fda_sample.read_bytes())

    pdf_path = tmp_path / "data" / "raw" / "icmr" / "t2d.pdf"
    pdf_path.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "1. DIABETES MANAGEMENT\nMetformin is first-line therapy in India.")
    doc.save(str(pdf_path))
    doc.close()

    manifest = Manifest(
        generated_on=date(2026, 12, 6),
        sources=[
            _sample_source(
                source_id="openfda-metformin",
                local_path="data/raw/openfda/metformin.json",
                sha256=compute_sha256(target_fda),
            ),
            _sample_source(
                source_id="icmr-hold-t2d",
                source_org="ICMR",
                region="India",
                year=2018,
                review_by_date="2023-12-31",
                commercial_use=False,
                license="ICMR Free-to-Read (Hold)",
                license_status="hold",
                local_path="data/raw/icmr/t2d.pdf",
                sha256=compute_sha256(pdf_path),
            ),
        ],
    )
    manifest_file = tmp_path / "data" / "manifest.json"
    manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    summary = run_ingestion_pipeline(
        manifest_path=manifest_file,
        repo_root=tmp_path,
        mode="commercial",
        dry_run=True,
        as_of_date=date(2026, 12, 6),
    )

    assert summary.allowed_sources == ["openfda-metformin"]
    assert [b.source_id for b in summary.blocked_sources] == ["icmr-hold-t2d"]
    assert summary.silver_files_written == 1
    assert summary.gold_files_written == 1
    assert summary.db_chunks_upserted == 0
    assert summary.quality_report.accepted_chunks > 0
    assert (tmp_path / "data" / "parsed" / "quality_report.json").exists()


def test_ingestion_db_removed_legacy_sql_and_verify_uses_shared_retrieval(
    monkeypatch: Any, capsys: Any
) -> None:
    import sys

    from ingestion import db as ingestion_db
    from ingestion import verify_retrieval

    assert not hasattr(ingestion_db, "HYBRID_CANDIDATE_SQL")
    assert not hasattr(ingestion_db, "query_hybrid_candidates")

    from orchestrator.retrieval import Candidate

    class _FakeEmbedder:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def embed_one(self, _text: str) -> list[float]:
            return [0.1] * 512

    class _FakeBackend:
        def search(
            self,
            query_text: str,
            _vec: Any,
            _k: int,
            *,
            n_candidates: int | None = None,
        ) -> list[Candidate]:
            _ = n_candidates
            assert "metformin" in query_text.lower()
            return [
                Candidate(
                    chunk_id="c1",
                    source_id="src-1",
                    source_org="openFDA",
                    title="Metformin",
                    evidence_tier=2,
                    year=2025,
                    parent_section="Contraindications",
                    text="Contraindicated below eGFR 30.",
                    rrf_score=0.03,
                    vector_score=0.8,
                    keyword_score=0.5,
                )
            ]

    monkeypatch.setattr(verify_retrieval, "BedrockTitanEmbedder", _FakeEmbedder)
    monkeypatch.setattr(verify_retrieval, "build_backend", lambda _cfg, **_kw: _FakeBackend())
    monkeypatch.setattr(sys, "argv", ["verify_retrieval.py", "--query", "metformin renal"])
    verify_retrieval.main()
    out = capsys.readouterr().out
    assert "[c1] org=openFDA tier=2" in out
