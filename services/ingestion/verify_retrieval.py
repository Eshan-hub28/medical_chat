"""Hybrid retrieval sanity check: 20-25 candidates, diversity slots, and tier ordering."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ingestion.db import resolve_database_url
from ingestion.embedder import BedrockTitanEmbedder, Embedder
from ingestion.models import ChunkRecord

_SERVICES_ROOT = Path(__file__).resolve().parents[1]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.retrieval import (  # noqa: E402
    RetrievalConfig,
    build_backend,
)
from orchestrator.retrieval import (  # noqa: E402
    search as retrieval_search,
)

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def diversify_and_order_results(
    candidates: list[dict[str, Any]],
    *,
    final_limit: int = 8,
    max_per_source_org: int = 3,
) -> list[dict[str, Any]]:
    """Select up to `final_limit` passages with source-slot diversity, ordered by tier.

    Per Execution Plan Section 1.3 & Rule 11:
    1. Prevents any single source_org (e.g. national guidelines) from crowding out drug labels.
    2. Reorders ONLY by (evidence_tier ASC, hybrid_score DESC); never drops selected citations.
    """
    if not candidates or final_limit <= 0:
        return []

    ranked = sorted(
        candidates,
        key=lambda item: float(item.get("rrf_score", item.get("hybrid_score", 0.0))),
        reverse=True,
    )

    by_org: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in ranked:
        by_org[str(item.get("source_org", "unknown"))].append(item)

    org_order = sorted(
        by_org.keys(),
        key=lambda org: float(
            by_org[org][0].get("rrf_score", by_org[org][0].get("hybrid_score", 0.0))
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    org_counts: dict[str, int] = defaultdict(int)

    # Round-robin across source_org buckets up to max_per_source_org
    while len(selected) < final_limit:
        progressed = False
        for org in org_order:
            if len(selected) >= final_limit:
                break
            if org_counts[org] >= max_per_source_org:
                continue
            bucket = by_org[org]
            while bucket and str(bucket[0].get("chunk_id")) in selected_ids:
                bucket.pop(0)
            if bucket:
                chosen = bucket.pop(0)
                selected.append(chosen)
                selected_ids.add(str(chosen.get("chunk_id")))
                org_counts[org] += 1
                progressed = True
        if not progressed:
            break

    # If still under final_limit (e.g. fewer distinct orgs), fill from remaining candidates
    if len(selected) < final_limit:
        for item in ranked:
            if len(selected) >= final_limit:
                break
            cid = str(item.get("chunk_id"))
            if cid not in selected_ids:
                selected.append(item)
                selected_ids.add(cid)

    # Evidence-tier ordering (Tier 1 best -> Tier 6 last), reorder only, never drop
    return sorted(
        selected,
        key=lambda item: (
            int(item.get("evidence_tier", 6)),
            -float(item.get("rrf_score", item.get("hybrid_score", 0.0))),
        ),
    )


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def score_and_rank_in_memory(
    chunks: list[ChunkRecord],
    *,
    query_text: str,
    embedder: Embedder,
    candidate_limit: int = 25,
    final_limit: int = 8,
    max_per_source_org: int = 3,
) -> list[dict[str, Any]]:
    """Offline hybrid vector + lexical RRF retrieval for unit testing without Postgres."""
    if not chunks:
        return []

    q_vec = embedder.embed_texts([query_text])[0]
    c_vecs = embedder.embed_texts([c.text for c in chunks])
    q_terms = set(_WORD_RE.findall(query_text.lower()))

    scored_vec: list[tuple[int, float]] = []
    scored_kw: list[tuple[int, float]] = []

    for idx, (chunk, c_vec) in enumerate(zip(chunks, c_vecs, strict=True)):
        vec_s = _cosine(q_vec, c_vec)
        c_terms = _WORD_RE.findall(chunk.text.lower())
        tf_hits = sum(c_terms.count(t) for t in q_terms)
        kw_s = tf_hits / max(1, len(q_terms))
        scored_vec.append((idx, vec_s))
        scored_kw.append((idx, kw_s))

    vec_ranks = {
        idx: rank
        for rank, (idx, _) in enumerate(
            sorted(scored_vec, key=lambda x: x[1], reverse=True), start=1
        )
    }
    kw_ranks = {
        idx: rank
        for rank, (idx, _) in enumerate(
            sorted(scored_kw, key=lambda x: x[1], reverse=True), start=1
        )
    }
    vec_scores = dict(scored_vec)
    kw_scores = dict(scored_kw)

    candidates: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        rrf = (1.0 / (60.0 + vec_ranks[idx])) + (1.0 / (60.0 + kw_ranks[idx]))
        row = chunk.model_dump()
        row["vector_score"] = vec_scores[idx]
        row["bm25_score"] = kw_scores[idx]
        row["rrf_score"] = rrf
        candidates.append(row)

    candidates.sort(key=lambda r: float(r["rrf_score"]), reverse=True)
    top_candidates = candidates[:candidate_limit]
    return diversify_and_order_results(
        top_candidates,
        final_limit=final_limit,
        max_per_source_org=max_per_source_org,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify hybrid pgvector + tsvector retrieval with source-slot diversity."
    )
    parser.add_argument(
        "--query",
        default=(
            "What are the renal contraindications, eGFR thresholds, lactic acidosis warnings, "
            "and guideline guidance for Metformin in Type 2 Diabetes?"
        ),
    )
    parser.add_argument("--candidate-limit", type=int, default=24)
    parser.add_argument("--final-limit", type=int, default=8)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--cache-path", default="data/parsed/cache/titan_v2_embeddings.sqlite")
    args = parser.parse_args()

    embedder = BedrockTitanEmbedder(cache_path=Path(args.cache_path))
    q_vec = embedder.embed_one(args.query)

    cfg = RetrievalConfig.from_env(
        backend="local",
        database_url=resolve_database_url(args.database_url),
        environment=os.getenv("ENVIRONMENT", "local"),
    )
    backend = build_backend(cfg, log_warning=False)
    hits = retrieval_search(args.query, q_vec, args.candidate_limit, backend=backend)
    candidates = [{**asdict(c), "bm25_score": c.keyword_score} for c in hits]

    results = diversify_and_order_results(
        candidates,
        final_limit=args.final_limit,
    )

    print(
        f"Retrieved {len(candidates)} hybrid candidates -> "
        f"selected {len(results)} diversified passages:\n"
    )
    for idx, item in enumerate(results, start=1):
        print(
            f"{idx}. [{item['chunk_id']}] org={item['source_org']} tier={item['evidence_tier']} "
            f"year={item['year']} expired={item['is_expired']} "
            f"freshness_review={item['needs_freshness_review']}\n"
            f"   section={item['parent_section']} | rrf={item['rrf_score']:.5f}\n"
            f"   {item['text'][:240]}...\n"
        )


if __name__ == "__main__":
    main()
