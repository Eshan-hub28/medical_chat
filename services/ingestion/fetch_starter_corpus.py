import json
import urllib.request
import urllib.parse
from datetime import date, timedelta
from pathlib import Path

BASE = Path("data/raw")
MANIFEST_PATH = Path("data/manifest.json")
TODAY = date.today().isoformat()
REVIEW_BY = (date.today() + timedelta(days=365)).isoformat()

entries = []

def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "DocPedia-PreBuild/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))

# 1. openFDA Drug Labels (Public Domain / CC0)
for drug in ["metformin", "amoxicillin", "atorvastatin", "amlodipine", "acetaminophen"]:
    url = f"https://api.fda.gov/drug/label.json?search=openfda.generic_name:{urllib.parse.quote(drug)}&limit=1"
    try:
        data = fetch_json(url)
        out_path = BASE / "openfda" / f"{drug}.json"
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        entries.append({
            "source_id": f"openfda-{drug}",
            "source_org": "openFDA",
            "title": f"FDA Drug Label: {drug.title()}",
            "specialty": "Drug Safety",
            "region": "US",
            "year": 2026,
            "evidence_grade": "Regulatory Drug Label",
            "license": "Public Domain (openFDA CC0)",
            "source_url": url,
            "retrieved_date": TODAY,
            "review_by_date": REVIEW_BY,
            "local_path": str(out_path).replace("\\", "/"),
        })
        print(f"Downloaded openFDA: {drug}")
    except Exception as e:
        print(f"Skipped openFDA {drug}: {e}")

# 2. DailyMed SPL Metadata (NLM Public Domain)
for drug in ["metformin", "amlodipine"]:
    url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={urllib.parse.quote(drug)}&pagesize=2"
    try:
        data = fetch_json(url)
        out_path = BASE / "dailymed" / f"{drug}_spls.json"
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        entries.append({
            "source_id": f"dailymed-{drug}",
            "source_org": "DailyMed (NLM)",
            "title": f"DailyMed SPL Listing: {drug.title()}",
            "specialty": "Drug Safety",
            "region": "US",
            "year": 2026,
            "evidence_grade": "Regulatory Drug Label",
            "license": "Public Domain (NLM)",
            "source_url": url,
            "retrieved_date": TODAY,
            "review_by_date": REVIEW_BY,
            "local_path": str(out_path).replace("\\", "/"),
        })
        print(f"Downloaded DailyMed: {drug}")
    except Exception as e:
        print(f"Skipped DailyMed {drug}: {e}")

# 3. Europe PMC Open-Access Subset (Open Access / CC-BY clinical reviews)
pmc_query = urllib.parse.quote('OPEN_ACCESS:y AND ("type 2 diabetes" OR "hypertension" OR "pediatric fever") AND REVIEW')
pmc_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={pmc_query}&format=json&resultType=lite&pageSize=5"
try:
    data = fetch_json(pmc_url)
    out_path = BASE / "pmc_oa" / "starter_reviews.json"
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    entries.append({
        "source_id": "pmc-oa-starter-reviews",
        "source_org": "Europe PMC / PMC Open Access",
        "title": "Open-Access Clinical Reviews (Diabetes, Hypertension, Pediatric Fever)",
        "specialty": "Internal Medicine / Pediatrics / Cardiology",
        "region": "Global",
        "year": 2026,
        "evidence_grade": "Review / Literature",
        "license": "PMC Open Access (Verify per-article CC license before commercial redist.)",
        "source_url": pmc_url,
        "retrieved_date": TODAY,
        "review_by_date": REVIEW_BY,
        "local_path": str(out_path).replace("\\", "/"),
    })
    print("Downloaded Europe PMC Open-Access starter reviews")
except Exception as e:
    print(f"Skipped Europe PMC: {e}")

# 4. Placeholder templates for your manually downloaded ICMR & WHO PDFs
for pdf in sorted((BASE / "icmr").glob("*.pdf")):
    entries.append({
        "source_id": f"icmr-{pdf.stem}",
        "source_org": "ICMR",
        "title": pdf.stem.replace("_", " ").replace("-", " "),
        "specialty": "General Medicine",
        "region": "India",
        "year": 2026,
        "evidence_grade": "National Guideline (India)",
        "license": "ICMR Free-to-Read (Confirm product reuse permission before commercial launch)",
        "source_url": "PASTE_OFFICIAL_ICMR_PDF_URL_HERE",
        "retrieved_date": TODAY,
        "review_by_date": REVIEW_BY,
        "local_path": str(pdf).replace("\\", "/"),
    })

for pdf in sorted((BASE / "who").glob("*.pdf")):
    entries.append({
        "source_id": f"who-{pdf.stem}",
        "source_org": "WHO",
        "title": pdf.stem.replace("_", " ").replace("-", " "),
        "specialty": "General Medicine",
        "region": "Global",
        "year": 2026,
        "evidence_grade": "International Guideline",
        "license": "CC BY-NC-SA 3.0 IGO (Verify commercial terms with WHO)",
        "source_url": "PASTE_OFFICIAL_WHO_PDF_URL_HERE",
        "retrieved_date": TODAY,
        "review_by_date": REVIEW_BY,
        "local_path": str(pdf).replace("\\", "/"),
    })

MANIFEST_PATH.write_text(json.dumps({"generated_on": TODAY, "sources": entries}, indent=2), encoding="utf-8")
print(f"\nManifest saved to {MANIFEST_PATH} with {len(entries)} entries.")
