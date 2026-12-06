"""Hybrid PostgreSQL pgvector + tsvector retriever with source-slot diversity & tier ordering."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .models import CitationMetadata

DEFAULT_DATABASE_URL = "postgresql://docpedia:docpedia_local_dev@localhost:5433/docpedia"
DEFAULT_EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIM = 512

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

_HYBRID_CANDIDATE_SQL = """
WITH vec_candidates AS (
    SELECT
        chunk_id,
        (1.0 - (embedding <=> %s::vector)) AS vector_score,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS vec_rank
    FROM chunks
    WHERE is_expired = FALSE
    ORDER BY embedding <=> %s::vector ASC
    LIMIT %s
),
bm25_candidates AS (
    SELECT
        chunk_id,
        ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) AS bm25_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC
        ) AS bm25_rank
    FROM chunks
    WHERE is_expired = FALSE
      AND search_tsv @@ websearch_to_tsquery('english', %s)
    ORDER BY bm25_score DESC
    LIMIT %s
),
fused AS (
    SELECT
        COALESCE(v.chunk_id, b.chunk_id) AS chunk_id,
        COALESCE(v.vector_score, 0.0) AS vector_score,
        COALESCE(b.bm25_score, 0.0) AS bm25_score,
        (
            COALESCE(1.0 / (60.0 + v.vec_rank), 0.0)
            + COALESCE(1.0 / (60.0 + b.bm25_rank), 0.0)
        ) AS rrf_score
    FROM vec_candidates v
    FULL OUTER JOIN bm25_candidates b ON v.chunk_id = b.chunk_id
)
SELECT
    c.chunk_id,
    c.source_id,
    c.source_org,
    c.title,
    c.specialty,
    c.region,
    c.year,
    c.evidence_tier,
    c.topic_key,
    c.direction,
    c.source_url,
    c.parent_section,
    c.needs_freshness_review,
    c.is_expired,
    c.index_version,
    c.text,
    f.vector_score,
    f.bm25_score,
    f.rrf_score
FROM fused f
JOIN chunks c ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC
LIMIT %s;
"""


@dataclass(frozen=True)
class RetrievalResult:
    citations: list[CitationMetadata]
    index_version: str = "pgvector-v1"
    db_available: bool = True
    error: str | None = None


def resolve_database_url(explicit: str | None = None) -> str:
    raw = (explicit or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL).strip()
    if raw.startswith("postgresql+psycopg://"):
        return "postgresql://" + raw[len("postgresql+psycopg://") :]
    return raw


def hash_embed(text: str, dimensions: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic unit-norm fallback embedding when Bedrock Titan is unavailable."""
    vec = [0.0] * dimensions
    tokens = _TOKEN_RE.findall(text.lower()) or ["empty"]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dimensions
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_query_titan(
    query: str,
    *,
    region_name: str = "ap-south-1",
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    bedrock_client: Any | None = None,
) -> list[float]:
    """Embed query text using Bedrock Titan Text Embeddings v2 (512-dim)."""
    try:
        if bedrock_client is None:
            import boto3  # type: ignore[import-not-found, import-untyped]

            bedrock_client = boto3.client("bedrock-runtime", region_name=region_name)
        body = json.dumps({"inputText": query, "dimensions": EMBEDDING_DIM, "normalize": True})
        response = bedrock_client.invoke_model(
            modelId=model_id,
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        payload = json.loads(response["body"].read().decode("utf-8"))
        embedding = payload.get("embedding")
        if isinstance(embedding, list) and len(embedding) == EMBEDDING_DIM:
            return [float(x) for x in embedding]
    except Exception:
        pass
    return hash_embed(query)


def diversify_and_order_citations(
    candidates: list[CitationMetadata],
    *,
    final_limit: int = 8,
    max_per_source_org: int = 3,
) -> list[CitationMetadata]:
    """Drop expired chunks, apply source-slot diversity (20-25 -> 5-8), and order by tier 1..6.

    Reorders ONLY by (evidence_tier ASC, score DESC) — never drops a selected citation.
    """
    if not candidates or final_limit <= 0:
        return []

    active = [c for c in candidates if not c.is_expired]
    if not active:
        return []

    ranked = sorted(active, key=lambda c: c.score, reverse=True)

    by_org: dict[str, list[CitationMetadata]] = defaultdict(list)
    for item in ranked:
        by_org[item.source_org or "unknown"].append(item)

    org_order = sorted(
        by_org.keys(),
        key=lambda org: by_org[org][0].score,
        reverse=True,
    )

    selected: list[CitationMetadata] = []
    selected_ids: set[str] = set()
    org_counts: dict[str, int] = defaultdict(int)

    while len(selected) < final_limit:
        progressed = False
        for org in org_order:
            if len(selected) >= final_limit:
                break
            if org_counts[org] >= max_per_source_org:
                continue
            bucket = by_org[org]
            while bucket and bucket[0].chunk_id in selected_ids:
                bucket.pop(0)
            if bucket:
                chosen = bucket.pop(0)
                selected.append(chosen)
                selected_ids.add(chosen.chunk_id)
                org_counts[org] += 1
                progressed = True
        if not progressed:
            break

    if len(selected) < final_limit:
        for item in ranked:
            if len(selected) >= final_limit:
                break
            if item.chunk_id not in selected_ids:
                selected.append(item)
                selected_ids.add(item.chunk_id)

    return sorted(selected, key=lambda c: (c.evidence_tier, -c.score))


class HybridRetriever:
    """Retrieves 20-25 hybrid candidates from pgvector + tsvector and selects 5-8 passages."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        aws_region: str = "ap-south-1",
        embedding_model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
        candidate_limit: int = 25,
        final_limit: int = 8,
        max_per_source_org: int = 3,
        candidate_fetcher: Callable[[str, int], tuple[list[CitationMetadata], str]] | None = None,
        bedrock_client: Any | None = None,
    ) -> None:
        self.database_url = resolve_database_url(database_url)
        self.aws_region = aws_region
        self.embedding_model_id = embedding_model_id
        self.candidate_limit = max(20, min(25, candidate_limit))
        self.final_limit = max(5, min(8, final_limit))
        self.max_per_source_org = max_per_source_org
        self._candidate_fetcher = candidate_fetcher
        self._bedrock_client = bedrock_client

    def retrieve(self, query: str) -> RetrievalResult:
        """Fetch 20-25 candidates, filter expired rows, diversify, and tier-order."""
        try:
            if self._candidate_fetcher is not None:
                raw_candidates, index_version = self._candidate_fetcher(
                    query, self.candidate_limit
                )
            else:
                raw_candidates, index_version = self._query_postgres(query)
        except Exception as exc:
            return RetrievalResult(
                citations=[],
                index_version="unavailable",
                db_available=False,
                error=str(exc),
            )

        selected = diversify_and_order_citations(
            raw_candidates,
            final_limit=self.final_limit,
            max_per_source_org=self.max_per_source_org,
        )
        return RetrievalResult(
            citations=selected,
            index_version=index_version,
            db_available=True,
        )

    def _query_postgres(self, query: str) -> tuple[list[CitationMetadata], str]:
        import psycopg
        from pgvector.psycopg import register_vector

        embedding = embed_query_titan(
            query,
            region_name=self.aws_region,
            model_id=self.embedding_model_id,
            bedrock_client=self._bedrock_client,
        )

        with psycopg.connect(self.database_url, connect_timeout=3) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    _HYBRID_CANDIDATE_SQL,
                    (
                        embedding,
                        embedding,
                        embedding,
                        self.candidate_limit,
                        query,
                        query,
                        query,
                        self.candidate_limit,
                        self.candidate_limit,
                    ),
                )
                rows = cur.fetchall()

        candidates: list[CitationMetadata] = []
        index_version = "pgvector-v1"
        for row in rows:
            (
                chunk_id,
                source_id,
                source_org,
                title,
                _specialty,
                region,
                year,
                evidence_tier,
                topic_key,
                direction,
                source_url,
                parent_section,
                needs_freshness_review,
                is_expired,
                row_index_version,
                text,
                _vector_score,
                _bm25_score,
                rrf_score,
            ) = row
            if row_index_version:
                index_version = str(row_index_version)
            candidates.append(
                CitationMetadata(
                    chunk_id=str(chunk_id),
                    source_id=str(source_id or ""),
                    source_org=str(source_org),
                    title=str(title),
                    year=int(year) if year is not None else None,
                    evidence_tier=int(evidence_tier or 6),
                    source_url=str(source_url or ""),
                    parent_section=str(parent_section or ""),
                    needs_freshness_review=bool(needs_freshness_review),
                    is_expired=bool(is_expired),
                    text=str(text),
                    topic_key=str(topic_key) if topic_key else None,
                    direction=str(direction) if direction else None,
                    region=str(region) if region else None,
                    score=float(rrf_score or 0.0),
                )
            )
        return candidates, index_version
