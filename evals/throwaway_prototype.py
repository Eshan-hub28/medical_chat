import json
import math
import re
from pathlib import Path
import boto3
from pypdf import PdfReader

# 1. Connect to chat-dev in Mumbai (ap-south-1) via SSO profile
session = boto3.Session(profile_name="chat-dev", region_name="ap-south-1")
bedrock = session.client("bedrock-runtime")

EMBED_MODEL = "amazon.titan-embed-text-v2:0"
CHAT_MODEL = "in.anthropic.claude-haiku-4-5-20251001-v1:0"

def get_embedding(text: str) -> list[float]:
    body = json.dumps({"inputText": text[:4000], "dimensions": 512, "normalize": True})
    resp = bedrock.invoke_model(modelId=EMBED_MODEL, body=body)
    return json.loads(resp["body"].read())["embedding"]

def cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def keyword_score(query: str, text: str) -> float:
    q_words = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    t_words = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
    if not q_words:
        return 0.0
    return len(q_words & t_words) / len(q_words)

# 2. Load & chunk real medical sources (openFDA Metformin + ICMR Type 2 Diabetes PDF)
chunks = []

fda_path = Path("data/raw/openfda/metformin.json")
if fda_path.exists():
    fda = json.loads(fda_path.read_text(encoding="utf-8"))
    label = fda["results"][0]
    for sec in ["boxed_warning", "contraindications", "warnings_and_cautions", "warnings", "dosage_and_administration", "indications_and_usage"]:
        vals = label.get(sec, [])
        if vals:
            txt = " ".join(vals)[:1800]
            chunks.append({
                "id": f"openfda-metformin-{sec}",
                "source": "openFDA Metformin Label",
                "region": "US",
                "text": txt,
            })

icmr_pdf = Path("data/raw/icmr/ICMR_GuidelinesType2diabetes2018_0.pdf")
if icmr_pdf.exists():
    reader = PdfReader(str(icmr_pdf))
    for i, page in enumerate(reader.pages[:25], start=1):  # First 25 pages for fast prototype
        txt = (page.extract_text() or "").strip()
        if len(txt) > 150:
            chunks.append({
                "id": f"icmr-t2d-2018-p{i}",
                "source": f"ICMR Type 2 Diabetes Guidelines (2018), p.{i}",
                "region": "India",
                "text": txt[:1800],
            })

print(f"Loaded {len(chunks)} chunks. Building mini Titan V2 embedding index...")
for c in chunks:
    c["vec"] = get_embedding(c["text"])
print("Index ready!\n")

# 3. Query & Hybrid Retrieve (Vector + Keyword)
question = "What are the renal contraindications, lactic acidosis warnings, and ICMR guidance for Metformin in Type 2 Diabetes?"
print(f"QUESTION: {question}\n")

q_vec = get_embedding(question)
scored = []
for c in chunks:
    vec_s = cosine_sim(q_vec, c["vec"])
    kw_s = keyword_score(question, c["text"])
    india_boost = 0.05 if c["region"] == "India" else 0.0
    total = (0.7 * vec_s) + (0.3 * kw_s) + india_boost
    scored.append((total, c))

scored.sort(key=lambda x: x[0], reverse=True)
top_chunks = [c for _, c in scored[:4]]

context_block = "\n\n".join(
    f"[{c['id']}] ({c['source']}, Region: {c['region']})\n{c['text']}"
    for c in top_chunks
)

system_prompt = """You are DocPedia, a clinical reference assistant for doctors in India.
Rules:
1. Answer ONLY using the supplied context passages. Do NOT invent facts or do math outside the text.
2. Put the BOTTOM LINE first, then short bullet details, then caveats.
3. Cite every claim inline using [chunk_id] (example: [openfda-metformin-contraindications]).
4. If the passages do not contain enough evidence, say "Insufficient evidence in retrieved sources."
"""

user_prompt = f"Context passages:\n{context_block}\n\nDoctor's question: {question}"

print("--- STREAMING ANSWER (Claude Haiku 4.5 India Profile) ---")
resp = bedrock.converse_stream(
    modelId=CHAT_MODEL,
    system=[{"text": system_prompt}],
    messages=[{"role": "user", "content": [{"text": user_prompt}]}],
    inferenceConfig={"maxTokens": 600, "temperature": 0.1},
)

for event in resp["stream"]:
    if "contentBlockDelta" in event:
        delta = event["contentBlockDelta"]["delta"]
        if "text" in delta:
            print(delta["text"], end="", flush=True)

print("\n\n--- RETRIEVED SOURCE PASSAGES (Click-to-Verify Preview) ---")
for c in top_chunks:
    print(f"\n[{c['id']}] {c['source']}:\n{c['text'][:350]}...")