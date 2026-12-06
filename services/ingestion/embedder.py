"""Bedrock Titan Text Embeddings V2 client with persistent local SQLite cache."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Protocol

TITAN_V2_MODEL_ID = "amazon.titan-embed-text-v2:0"
DEFAULT_DIMENSIONS = 512
DEFAULT_REGION = "ap-south-1"


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    model_id: str
    dimensions: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


def _cache_key(model_id: str, dimensions: int, text: str) -> str:
    payload = f"{model_id}|{dimensions}|{text}".encode()
    return hashlib.sha256(payload).hexdigest()


class LocalEmbeddingCache:
    """SQLite-backed disk cache to avoid re-billing Bedrock tokens across runs."""

    def __init__(self, cache_path: Path) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(cache_path))
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    vector_json TEXT NOT NULL
                )
                """
            )

    def get(self, key: str) -> list[float] | None:
        row = self._conn.execute(
            "SELECT vector_json FROM embedding_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return [float(x) for x in json.loads(row[0])]

    def put(self, key: str, model_id: str, dimensions: int, vector: list[float]) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO embedding_cache (
                    cache_key, model_id, dimensions, vector_json
                ) VALUES (?, ?, ?, ?)
                """,
                (key, model_id, dimensions, json.dumps(vector)),
            )

    def close(self) -> None:
        self._conn.close()


class BedrockTitanEmbedder:
    """Amazon Bedrock Titan Text Embeddings V2 (ap-south-1) with local disk cache."""

    def __init__(
        self,
        *,
        model_id: str = TITAN_V2_MODEL_ID,
        dimensions: int = DEFAULT_DIMENSIONS,
        region_name: str = DEFAULT_REGION,
        profile_name: str | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self.region_name = region_name
        self.profile_name = profile_name or os.getenv("AWS_PROFILE") or None
        self._cache = LocalEmbeddingCache(cache_path) if cache_path else None
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3

            session = (
                boto3.Session(profile_name=self.profile_name, region_name=self.region_name)
                if self.profile_name
                else boto3.Session(region_name=self.region_name)
            )
            self._client = session.client("bedrock-runtime")
        return self._client

    def embed_one(self, text: str) -> list[float]:
        trimmed = text[:8000]
        key = _cache_key(self.model_id, self.dimensions, trimmed)
        if self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        body = json.dumps(
            {
                "inputText": trimmed,
                "dimensions": self.dimensions,
                "normalize": True,
            }
        )
        resp = self._get_client().invoke_model(modelId=self.model_id, body=body)
        vec = [float(x) for x in json.loads(resp["body"].read())["embedding"]]
        if self._cache is not None:
            self._cache.put(key, self.model_id, self.dimensions, vec)
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class DeterministicTestEmbedder:
    """Offline deterministic 512-dim normalized bag-of-hash embedder for unit tests."""

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS) -> None:
        self.model_id = "deterministic-test-embedder"
        self.dimensions = dimensions

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = [tok for tok in text.lower().split() if tok]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]
