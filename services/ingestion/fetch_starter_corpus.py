"""Starter medical corpus fetcher with commercial-only Europe PMC / PMC OA filtering."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

BASE = Path("data/raw")
MANIFEST_PATH = Path("data/manifest.json")
TODAY = date.today().isoformat()
REVIEW_BY = (date.today() + timedelta(days=365)).isoformat()

ALLOWED_COMMERCIAL_PMC_LICENSES = frozenset({"cc0", "cc by", "cc by-sa", "cc by-nd"})


def is_commercial_pmc_license(license_value: str | None) -> bool:
    """Return True only for commercial-safe Creative Commons / CC0 licenses (exclude CC BY-NC)."""
    if not license_value:
        return False
    normalized = " ".join(license_value.lower().replace("-", " ").split())
    # Normalize "cc by sa" / "cc by nd" / "cc by" / "cc0" while rejecting any "-nc" / "nc"
    compact = " ".join(license_value.lower().split())
    if (
        "nc" in compact.replace("license", "").split("-")
        or "by-nc" in compact
        or "noncommercial" in compact
        or "non-commercial" in compact
    ):
        return False
    if compact in ALLOWED_COMMERCIAL_PMC_LICENSES:
        return True
    return any(
        compact.startswith(prefix)
        for prefix in ("cc0", "cc by ", "cc by-sa", "cc by-nd", "cc-by ", "cc-by-sa", "cc-by-nd")
    ) or normalized in {"cc0", "cc by", "cc by sa", "cc by nd"}


def filter_commercial_pmc_results(payload: dict[str, Any]) -> dict[str, Any]:
    """Filter Europe PMC search payload to strictly commercial-safe OA articles only."""
    result_list = payload.get("resultList", {})
    raw_results = result_list.get("result", [])
    filtered: list[dict[str, Any]] = []
    for item in raw_results:
        lic = item.get("license")
        if is_commercial_pmc_license(lic):
            filtered.append(item)
    return {
        **payload,
        "resultList": {
            **result_list,
            "result": filtered,
        },
        "commercial_filter_applied": True,
        "excluded_non_commercial_count": len(raw_results) - len(filtered),
    }


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest().lower()


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "DocPedia-Ingestion/1.0 (contact@docpedia.example)"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    entries: list[dict[str, Any]] = []

    # 1. openFDA Drug Labels (CC0 / Public Domain)
    for drug in ["metformin", "amoxicillin", "atorvastatin", "amlodipine", "acetaminophen"]:
        url = f"https://api.fda.gov/drug/label.json?search=openfda.generic_name:{urllib.parse.quote(drug)}&limit=1"
        try:
            data = _fetch_json(url)
            out_path = BASE / "openfda" / f"{drug}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            encoded = json.dumps(data, indent=2).encode("utf-8")
            out_path.write_bytes(encoded)
            entries.append(
                {
                    "source_id": f"openfda-{drug}",
                    "source_org": "openFDA",
                    "title": f"FDA Drug Label: {drug.title()}",
                    "specialty": "Drug Safety",
                    "region": "US",
                    "year": 2026,
                    "evidence_grade": "Regulatory Drug Label",
                    "evidence_tier": 3,
                    "license": "CC0 / Public Domain (openFDA - verify terms at open.fda.gov/terms)",
                    "commercial_use": True,
                    "license_status": "allowed",
                    "refresh_schedule": "weekly",
                    "owner": "clinical-data-eng",
                    "source_url": url,
                    "retrieved_date": TODAY,
                    "review_by_date": REVIEW_BY,
                    "local_path": str(out_path).replace("\\", "/"),
                    "sha256": _sha256_bytes(encoded),
                }
            )
            print(f"Downloaded openFDA: {drug}")
        except Exception as exc:
            print(f"Skipped openFDA {drug}: {exc}")

    # 2. DailyMed SPL Metadata (NLM Public Domain / verify ODbL note)
    for drug in ["metformin", "amlodipine"]:
        url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={urllib.parse.quote(drug)}&pagesize=2"
        try:
            data = _fetch_json(url)
            out_path = BASE / "dailymed" / f"{drug}_spls.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            encoded = json.dumps(data, indent=2).encode("utf-8")
            out_path.write_bytes(encoded)
            entries.append(
                {
                    "source_id": f"dailymed-{drug}",
                    "source_org": "DailyMed (NLM)",
                    "title": f"DailyMed SPL Listing: {drug.title()}",
                    "specialty": "Drug Safety",
                    "region": "US",
                    "year": 2026,
                    "evidence_grade": "Regulatory Drug Label",
                    "evidence_tier": 3,
                    "license": (
                        "Public Domain (NLM DailyMed - verify ODbL share-alike note on data.gov)"
                    ),
                    "commercial_use": True,
                    "license_status": "allowed",
                    "refresh_schedule": "weekly",
                    "owner": "clinical-data-eng",
                    "source_url": url,
                    "retrieved_date": TODAY,
                    "review_by_date": REVIEW_BY,
                    "local_path": str(out_path).replace("\\", "/"),
                    "sha256": _sha256_bytes(encoded),
                }
            )
            print(f"Downloaded DailyMed: {drug}")
        except Exception as exc:
            print(f"Skipped DailyMed {drug}: {exc}")

    # 3. Europe PMC Open-Access Subset â€” Commercial-use CC licenses ONLY
    pmc_query = urllib.parse.quote(
        'OPEN_ACCESS:y AND ("type 2 diabetes" OR "hypertension" OR "pediatric fever") '
        'AND REVIEW AND (LICENSE:"cc0" OR LICENSE:"cc by" OR LICENSE:"cc by-sa" '
        'OR LICENSE:"cc by-nd") '
        'AND NOT LICENSE:"cc by-nc" AND NOT LICENSE:"cc by-nc-sa" AND NOT LICENSE:"cc by-nc-nd"'
    )
    pmc_url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query={pmc_query}&format=json&resultType=core&pageSize=10"
    )
    try:
        raw_data = _fetch_json(pmc_url)
        filtered_data = filter_commercial_pmc_results(raw_data)
        out_path = BASE / "pmc_oa" / "starter_reviews.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(filtered_data, indent=2).encode("utf-8")
        out_path.write_bytes(encoded)
        entries.append(
            {
                "source_id": "pmc-oa-starter-reviews",
                "source_org": "Europe PMC / PMC Open Access",
                "title": (
                    "Open-Access Clinical Reviews "
                    "(Commercial-Use CC0/CC-BY/CC-BY-SA/CC-BY-ND Only)"
                ),
                "specialty": "Internal Medicine / Pediatrics / Cardiology",
                "region": "Global",
                "year": 2026,
                "evidence_grade": "Systematic Review / Literature",
                "evidence_tier": 1,
                "license": (
                    "PMC Commercial-Use Collection "
                    "(CC0, CC BY, CC BY-SA, CC BY-ND only; CC BY-NC excluded)"
                ),
                "commercial_use": True,
                "license_status": "allowed",
                "refresh_schedule": "weekly",
                "owner": "clinical-data-eng",
                "source_url": pmc_url,
                "retrieved_date": TODAY,
                "review_by_date": REVIEW_BY,
                "local_path": str(out_path).replace("\\", "/"),
                "sha256": _sha256_bytes(encoded),
            }
        )
        print("Downloaded Europe PMC commercial-only OA starter reviews")
    except Exception as exc:
        print(f"Skipped Europe PMC: {exc}")

    # 4. ICMR & WHO local PDFs â€” marked hold / commercial_use=False until written permission
    for pdf in sorted((BASE / "icmr").glob("*.pdf")):
        entries.append(
            {
                "source_id": f"icmr-{pdf.stem}",
                "source_org": "ICMR",
                "title": pdf.stem.replace("_", " ").replace("-", " "),
                "specialty": "General Medicine",
                "region": "India",
                "year": 2018 if "2018" in pdf.stem else 2022,
                "evidence_grade": "National Guideline (India)",
                "evidence_tier": 3,
                "license": "ICMR Free-to-Read (Hold: written commercial permission pending)",
                "commercial_use": False,
                "license_status": "hold",
                "refresh_schedule": "monthly",
                "owner": "clinical-advisory-india",
                "source_url": "https://www.icmr.gov.in/",
                "retrieved_date": TODAY,
                "review_by_date": "2023-12-31" if "2018" in pdf.stem else REVIEW_BY,
                "local_path": str(pdf).replace("\\", "/"),
                "sha256": _sha256_bytes(pdf.read_bytes()),
            }
        )

    for pdf in sorted((BASE / "who").glob("*.pdf")):
        entries.append(
            {
                "source_id": f"who-{pdf.stem}",
                "source_org": "WHO",
                "title": pdf.stem.replace("_", " ").replace("-", " "),
                "specialty": "General Medicine",
                "region": "Global",
                "year": 2021,
                "evidence_grade": "International Guideline",
                "evidence_tier": 3,
                "license": (
                    "CC BY-NC-SA 3.0 IGO (Hold: non-commercial; written WHO permission pending)"
                ),
                "commercial_use": False,
                "license_status": "hold",
                "refresh_schedule": "monthly",
                "owner": "clinical-advisory-global",
                "source_url": "https://iris.who.int/",
                "retrieved_date": TODAY,
                "review_by_date": REVIEW_BY,
                "local_path": str(pdf).replace("\\", "/"),
                "sha256": _sha256_bytes(pdf.read_bytes()),
            }
        )

    MANIFEST_PATH.write_text(
        json.dumps({"generated_on": TODAY, "sources": entries}, indent=2),
        encoding="utf-8",
    )
    print(f"\nManifest saved to {MANIFEST_PATH} with {len(entries)} entries.")


if __name__ == "__main__":
    main()
