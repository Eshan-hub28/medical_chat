"""Hybrid PostgreSQL pgvector + tsvector retriever with source-slot diversity & tier ordering."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .bedrock_config import (
    build_fast_bedrock_client,
    log_bedrock_retried_if_any,
    log_pipeline_degraded,
)
from .models import CitationMetadata
from .retrieval import (
    DEFAULT_LOCAL_DATABASE_URL,
    AuroraBackend,
    Candidate,
    KnowledgeBaseWaking,
    RetrievalBackend,
    RetrievalConfig,
    RetrievalConfigError,
    build_backend,
    is_database_resuming_error,
    resolve_database_url,
)
from .retrieval import (
    search as retrieval_search,
)

DEFAULT_DATABASE_URL = DEFAULT_LOCAL_DATABASE_URL
DEFAULT_EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIM = 512

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
logger = logging.getLogger(__name__)


class EmbeddingUnavailable(RuntimeError):
    """Raised when cloud Bedrock embedding fails on the Aurora backend."""

    def __init__(self, error_class: str = "EmbeddingUnavailable") -> None:
        self.error_class = error_class
        super().__init__(error_class)


@dataclass(frozen=True)
class RetrievalResult:
    citations: list[CitationMetadata]
    index_version: str = "pgvector-v1"
    db_available: bool = True
    error: str | None = None


def candidate_to_citation(candidate: Candidate) -> CitationMetadata:
    """Map a unified retrieval Candidate onto CitationMetadata without dropping fields."""
    return CitationMetadata(
        chunk_id=candidate.chunk_id,
        source_id=candidate.source_id,
        source_org=candidate.source_org,
        title=candidate.title,
        year=candidate.year,
        evidence_tier=candidate.evidence_tier,
        source_url=candidate.source_url,
        parent_section=candidate.parent_section,
        needs_freshness_review=candidate.needs_freshness_review,
        is_expired=candidate.is_expired,
        text=candidate.text,
        topic_key=candidate.topic_key,
        direction=candidate.direction,
        region=candidate.region,
        score=float(candidate.rrf_score),
    )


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
    raise_on_error: bool = False,
) -> list[float]:
    """Embed query text using Bedrock Titan Text Embeddings v2 (512-dim)."""
    try:
        client = bedrock_client or build_fast_bedrock_client(region_name)
        body = json.dumps({"inputText": query, "dimensions": EMBEDDING_DIM, "normalize": True})
        response = client.invoke_model(
            modelId=model_id,
            contentType="application/json",
            accept="application/json",
            body=body,
        )
        retries_str = log_bedrock_retried_if_any(
            logger, stage="embedding", response=response
        )
        payload = json.loads(response["body"].read().decode("utf-8"))
        embedding = payload.get("embedding")
        if isinstance(embedding, list) and len(embedding) == EMBEDDING_DIM:
            return [float(x) for x in embedding]
        log_pipeline_degraded(
            logger,
            stage="embedding",
            error_class="InvalidEmbeddingSize",
            error_code="none",
            retry_attempts=retries_str,
        )
        if raise_on_error:
            raise EmbeddingUnavailable("InvalidEmbeddingSize")
    except EmbeddingUnavailable:
        raise
    except Exception as exc:
        log_pipeline_degraded(
            logger,
            stage="embedding",
            error_class=type(exc).__name__,
            exc=exc,
        )
        if raise_on_error:
            raise EmbeddingUnavailable(type(exc).__name__) from exc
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
        backend: RetrievalBackend | None = None,
    ) -> None:
        self.database_url = resolve_database_url(database_url)
        self.aws_region = aws_region
        self.embedding_model_id = embedding_model_id
        self.candidate_limit = max(20, min(25, candidate_limit))
        self.final_limit = max(5, min(8, final_limit))
        self.max_per_source_org = max_per_source_org
        self._candidate_fetcher = candidate_fetcher
        self._bedrock_client = bedrock_client
        self._backend: RetrievalBackend | None = backend

        # Validate RETRIEVAL_BACKEND eagerly at startup unless running inside mocked unit tests
        # (where create_app() runs at import time without RETRIEVAL_BACKEND in the shell).
        if (
            self._candidate_fetcher is None
            and self._backend is None
            and (os.getenv("RETRIEVAL_BACKEND") is not None or "pytest" not in sys.modules)
        ):
            self._backend = self._build_configured_backend()

    def _build_configured_backend(self) -> RetrievalBackend:
        config = RetrievalConfig.from_env(
            database_url=self.database_url,
            aws_region=self.aws_region,
        )
        return build_backend(config)

    def retrieve(self, query: str) -> RetrievalResult:
        """Fetch 20-25 candidates, filter expired rows, diversify, and tier-order."""
        try:
            if self._candidate_fetcher is not None:
                raw_candidates, index_version = self._candidate_fetcher(
                    query, self.candidate_limit
                )
            else:
                raw_candidates, index_version = self._query_via_retrieval(query)
        except (KnowledgeBaseWaking, RetrievalConfigError):
            raise
        except EmbeddingUnavailable as exc:
            return RetrievalResult(
                citations=[],
                index_version="unavailable",
                db_available=False,
                error=type(exc).__name__,
            )
        except Exception as exc:
            log_pipeline_degraded(
                logger,
                stage="retrieval",
                error_class=type(exc).__name__,
                exc=exc,
            )
            return RetrievalResult(
                citations=[],
                index_version="unavailable",
                db_available=False,
                error=type(exc).__name__,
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

    def _query_via_retrieval(self, query: str) -> tuple[list[CitationMetadata], str]:
        if self._backend is None:
            self._backend = self._build_configured_backend()

        embedding = embed_query_titan(
            query,
            region_name=self.aws_region,
            model_id=self.embedding_model_id,
            bedrock_client=self._bedrock_client,
            raise_on_error=isinstance(self._backend, AuroraBackend),
        )

        rows = retrieval_search(
            query,
            embedding,
            self.candidate_limit,
            backend=self._backend,
        )
        candidates = [candidate_to_citation(candidate) for candidate in rows]
        index_version = next(
            (c.index_version for c in rows if c.index_version),
            "pgvector-v1",
        )
        return candidates, index_version

    def retrieve_with_waking_events(
        self,
        query: str,
        *,
        max_wait_s: float = 60.0,
        poll_interval_s: float = 5.0,
        sleep_fn: Callable[[float], Any] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> Iterator[dict[str, Any] | RetrievalResult]:
        """Yield SSE `status` events while Aurora wakes (up to 60s), then `RetrievalResult`."""
        embedding: list[float] | None = None
        if self._candidate_fetcher is None:
            if self._backend is None:
                self._backend = self._build_configured_backend()
            try:
                embedding = embed_query_titan(
                    query,
                    region_name=self.aws_region,
                    model_id=self.embedding_model_id,
                    bedrock_client=self._bedrock_client,
                    raise_on_error=isinstance(self._backend, AuroraBackend),
                )
            except EmbeddingUnavailable as exc:
                yield RetrievalResult(
                    citations=[],
                    index_version="unavailable",
                    db_available=False,
                    error=type(exc).__name__,
                )
                return

        started = clock_fn()
        while True:
            try:
                if self._candidate_fetcher is not None:
                    raw_candidates, index_version = self._candidate_fetcher(
                        query, self.candidate_limit
                    )
                else:
                    assert self._backend is not None and embedding is not None
                    if isinstance(self._backend, AuroraBackend):
                        rows = self._backend.search(
                            query,
                            embedding,
                            self.candidate_limit,
                            retry_delays=(),
                        )
                    else:
                        rows = retrieval_search(
                            query,
                            embedding,
                            self.candidate_limit,
                            backend=self._backend,
                        )
                    raw_candidates = [candidate_to_citation(c) for c in rows]
                    index_version = next(
                        (c.index_version for c in rows if c.index_version),
                        "pgvector-v1",
                    )
                selected = diversify_and_order_citations(
                    raw_candidates,
                    final_limit=self.final_limit,
                    max_per_source_org=self.max_per_source_org,
                )
                yield RetrievalResult(
                    citations=selected,
                    index_version=index_version,
                    db_available=True,
                )
                return
            except RetrievalConfigError:
                raise
            except Exception as exc:
                if not isinstance(exc, KnowledgeBaseWaking) and not is_database_resuming_error(
                    exc
                ):
                    log_pipeline_degraded(
                        logger,
                        stage="retrieval",
                        error_class=type(exc).__name__,
                        exc=exc,
                    )
                    yield RetrievalResult(
                        citations=[],
                        index_version="unavailable",
                        db_available=False,
                        error=type(exc).__name__,
                    )
                    return

                elapsed = clock_fn() - started
                if elapsed >= max_wait_s:
                    yield {"event": "error", "data": {"error": "knowledge_base_waking"}}
                    return
                yield {
                    "event": "status",
                    "data": {"state": "waking", "elapsed_s": int(elapsed)},
                }
                remaining = max_wait_s - elapsed
                wait_s = min(poll_interval_s, remaining)
                if wait_s > 0:
                    sleep_fn(wait_s)
