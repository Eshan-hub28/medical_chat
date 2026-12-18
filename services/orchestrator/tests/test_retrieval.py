"""Offline unit tests for services/orchestrator/retrieval unified hybrid search."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import pytest

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.retrieval import (  # noqa: E402
    HYBRID_SEARCH_SQL,
    NON_PROD_ENVIRONMENTS,
    AuroraBackend,
    Candidate,
    KnowledgeBaseWaking,
    LocalBackend,
    RetrievalConfig,
    RetrievalConfigError,
    build_backend,
    reset_backend_cache,
    resolve_require_prod,
    search,
    sql_for_psycopg,
)
from orchestrator.retriever import EmbeddingUnavailable, HybridRetriever, embed_query_titan  # noqa: E402


class _FakeDatabaseResumingException(Exception):
    def __init__(self, msg: str = "Aurora DB cluster is resuming after being auto-paused") -> None:
        super().__init__(msg)
        self.response = {"Error": {"Code": "DatabaseResumingException", "Message": msg}}


def _sample_record(chunk_id: str = "c1", *, prod_allowed: bool = True) -> list[dict[str, Any]]:
    return [
        {"stringValue": chunk_id},
        {"stringValue": "src_icmr_1"},
        {"stringValue": "ICMR"},
        {"stringValue": "ICMR STW Diabetes"},
        {"stringValue": "Endocrinology"},
        {"stringValue": "India"},
        {"longValue": 2024},
        {"longValue": 1},
        {"stringValue": "t2dm_first_line"},
        {"stringValue": "recommend"},
        {"stringValue": "https://icmr.gov.in/dm"},
        {"stringValue": "Management"},
        {"booleanValue": False},
        {"booleanValue": False},
        {"stringValue": "pgvector-v1"},
        {"stringValue": "Metformin 500 mg OD or BD is first-line therapy."},
        {"booleanValue": prod_allowed},
        {"doubleValue": 0.85},
        {"doubleValue": 0.42},
        {"doubleValue": 0.032},
    ]


@pytest.mark.parametrize(
    ("env_value", "expected_require_prod"),
    [
        ("dev", False),
        ("chat-dev", False),
        (" Chat-Dev ", False),
        ("local", False),
        ("chat-stag", True),
        ("chat-prod", True),
        ("staging", True),
        ("prod", True),
        ("", True),
        (None, True),
        ("development", True),
        ("dev-prod", True),
    ],
)
def test_licence_gate_require_prod_normalisation(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str | None,
    expected_require_prod: bool,
) -> None:
    assert NON_PROD_ENVIRONMENTS == frozenset({"dev", "chat-dev", "local"})
    if env_value is None:
        monkeypatch.delenv("ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("ENVIRONMENT", env_value)

    require_prod, _ = resolve_require_prod()
    assert require_prod is expected_require_prod

    cfg = RetrievalConfig.from_env(backend="local", database_url="postgresql://x/db")
    assert cfg.require_prod is expected_require_prod


def test_config_fails_fast_on_missing_or_unknown_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETRIEVAL_BACKEND", raising=False)
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig.from_env()

    monkeypatch.setenv("RETRIEVAL_BACKEND", "")
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig.from_env()

    monkeypatch.setenv("RETRIEVAL_BACKEND", "opensearch")
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig.from_env()

    monkeypatch.setenv("RETRIEVAL_BACKEND", "aurora")
    monkeypatch.delenv("DB_CLUSTER_ARN", raising=False)
    monkeypatch.delenv("DB_SECRET_ARN", raising=False)
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig.from_env()


def test_startup_warning_logged_once_only_when_non_prod(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reset_backend_cache()
    dev_cfg = RetrievalConfig.from_env(
        backend="local",
        database_url="postgresql://user:pw@localhost:5433/docpedia",
        environment=" Chat-Dev ",
    )
    with caplog.at_level(logging.WARNING, logger="orchestrator.retrieval.store"):
        build_backend(dev_cfg)

    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Chat-Dev" in warnings[0].message

    caplog.clear()
    prod_cfg = RetrievalConfig.from_env(
        backend="local",
        database_url="postgresql://user:pw@localhost:5433/docpedia",
        environment="chat-prod",
    )
    with caplog.at_level(logging.WARNING, logger="orchestrator.retrieval.store"):
        build_backend(prod_cfg)
    assert [rec for rec in caplog.records if rec.levelno == logging.WARNING] == []


def test_shared_sql_has_or_tsquery_licence_gate_and_psycopg_conversion() -> None:
    # Verify OR keyword transformation and empty-query safety
    assert "plainto_tsquery('english', :q_text)" in HYBRID_SEARCH_SQL
    assert "replace(pt.q_txt, ' & ', ' | ')::tsquery" in HYBRID_SEARCH_SQL
    assert "WHEN pt.q_txt = '' THEN NULL::tsquery" in HYBRID_SEARCH_SQL
    assert "ts_rank_cd(c.search_tsv, kq.q, 32)" in HYBRID_SEARCH_SQL

    # Verify BOTH CTEs enforce sources join and prod_allowed licence gate
    assert HYBRID_SEARCH_SQL.count("JOIN sources s ON s.source_id = c.source_id") == 2
    assert HYBRID_SEARCH_SQL.count("(c.prod_allowed = TRUE AND s.prod_allowed = TRUE)") == 2

    converted = sql_for_psycopg(HYBRID_SEARCH_SQL)
    for param in ("q_text", "q_emb", "n_candidates", "k", "require_prod"):
        assert f"%({param})s" in converted
        assert f":{param}" not in converted
    # Postgres type casts must remain untouched
    assert "::tsquery" in converted
    assert "::double precision" in converted
    assert "::text" in converted


def test_aurora_backend_resumes_and_succeeds_or_raises_knowledge_base_waking() -> None:
    cfg = RetrievalConfig.from_env(
        backend="aurora",
        db_cluster_arn="arn:aws:rds:ap-south-1:718205845785:cluster:docpedia",
        db_secret_arn="arn:aws:secretsmanager:ap-south-1:718205845785:secret:docpedia",
        db_name="docpedia",
        environment="chat-dev",
    )

    class _FlakyThenHealthyRdsClient:
        def __init__(self, fail_times: int) -> None:
            self.fail_times = fail_times
            self.calls = 0
            self.last_kwargs: dict[str, Any] = {}

        def execute_statement(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            self.last_kwargs = kwargs
            if self.calls <= self.fail_times:
                raise _FakeDatabaseResumingException()
            return {"records": [_sample_record("c_aurora_1")]}

    sleeps: list[float] = []
    client_ok = _FlakyThenHealthyRdsClient(fail_times=2)
    backend_ok = AuroraBackend(
        cfg,
        rds_client=client_ok,
        retry_delays=(1.5, 3.0, 4.5, 6.0),
        sleep_fn=sleeps.append,
    )
    results = search("first line treatment diabetes", [0.1] * 512, 5, backend=backend_ok)
    assert len(results) == 1
    assert results[0].chunk_id == "c_aurora_1"
    assert results[0].keyword_score == pytest.approx(0.42)
    assert results[0].rrf_score == pytest.approx(0.032)
    assert sleeps == [1.5, 3.0]
    param_map = {p["name"]: p["value"] for p in client_ok.last_kwargs["parameters"]}
    assert param_map["require_prod"] == {"booleanValue": False}
    assert param_map["k"] == {"longValue": 5}

    # Exceed retry budget -> KnowledgeBaseWaking
    sleeps_waking: list[float] = []
    client_still_waking = _FlakyThenHealthyRdsClient(fail_times=10)
    backend_waking = AuroraBackend(
        cfg,
        rds_client=client_still_waking,
        retry_delays=(1.5, 3.0, 4.5, 6.0),
        sleep_fn=sleeps_waking.append,
    )
    with pytest.raises(KnowledgeBaseWaking) as exc_info:
        search("diabetes dosing", [0.1] * 512, 5, backend=backend_waking)
    assert exc_info.value.retry_after_s == 20
    assert sum(sleeps_waking) <= 15.0

    # Propagates through HybridRetriever without being swallowed as empty citations
    class _StubEmbedBody:
        def read(self) -> bytes:
            import json

            return json.dumps({"embedding": [0.1] * 512}).encode("utf-8")

    class _StubEmbedClient:
        def invoke_model(self, **_kwargs: Any) -> dict[str, Any]:
            return {"body": _StubEmbedBody()}

    retriever = HybridRetriever(backend=backend_waking, bedrock_client=_StubEmbedClient())
    with pytest.raises(KnowledgeBaseWaking):
        retriever.retrieve("diabetes dosing")


def test_aurora_embedding_failure_raises_and_marks_retrieval_unavailable_while_local_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from botocore.exceptions import ClientError

    aurora_cfg = RetrievalConfig.from_env(
        backend="aurora",
        db_cluster_arn="arn:aws:rds:ap-south-1:718205845785:cluster:docpedia",
        db_secret_arn="arn:aws:secretsmanager:ap-south-1:718205845785:secret:docpedia",
        db_name="docpedia",
        environment="chat-dev",
    )

    class _FailingEmbedClient:
        def invoke_model(self, **_kwargs: Any) -> dict[str, Any]:
            raise ClientError(
                {
                    "Error": {"Code": "ThrottlingException", "Message": "Embed throttled"},
                    "ResponseMetadata": {"RetryAttempts": 1},
                },
                "InvokeModel",
            )

    aurora_retriever = HybridRetriever(
        backend=AuroraBackend(aurora_cfg, rds_client=object()),
        bedrock_client=_FailingEmbedClient(),
    )
    sentinel_query = "SENTINEL-Q-7f3a metformin embedding"
    with caplog.at_level(logging.WARNING, logger="orchestrator.retriever"):
        res_sync = aurora_retriever.retrieve(sentinel_query)
    assert res_sync.db_available is False
    assert res_sync.citations == []
    assert res_sync.error == "EmbeddingUnavailable"
    assert sentinel_query not in caplog.text
    assert any(
        "pipeline_degraded stage=embedding error_class=ClientError "
        "error_code=ThrottlingException retry_attempts=1" in rec.getMessage()
        for rec in caplog.records
    )

    # Stream path (retrieve_with_waking_events) also yields db_available=False on error
    stream_items = list(aurora_retriever.retrieve_with_waking_events(sentinel_query))
    assert len(stream_items) == 1
    assert stream_items[0].db_available is False
    assert stream_items[0].error == "EmbeddingUnavailable"

    # Local backend keeps deterministic hash_embed fallback cleanly
    local_cfg = RetrievalConfig.from_env(
        backend="local",
        database_url="postgresql://user:pw@localhost:5433/docpedia",
        environment="local",
    )
    local_backend = LocalBackend(local_cfg)

    class _StubLocalBackend(LocalBackend):
        def search(
            self, query_text: str, query_embedding: Any, k: int, **_kw: Any
        ) -> list[Candidate]:
            assert len(query_embedding) == 512
            return [
                Candidate(
                    chunk_id="c_local_1",
                    source_id="src_local",
                    source_org="openFDA",
                    title="Metformin",
                )
            ]

    _ = local_backend
    local_retriever = HybridRetriever(
        backend=_StubLocalBackend(local_cfg),
        bedrock_client=_FailingEmbedClient(),
    )
    local_res = local_retriever.retrieve(sentinel_query)
    assert local_res.db_available is True
    assert [c.chunk_id for c in local_res.citations] == ["c_local_1"]

    # Wrong-size embedding raises EmbeddingUnavailable when raise_on_error=True
    class _WrongSizeBody:
        def read(self) -> bytes:
            return b'{"embedding": [0.1, 0.2]}'

    class _WrongSizeEmbedClient:
        def invoke_model(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ResponseMetadata": {"RetryAttempts": 2}, "body": _WrongSizeBody()}

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="orchestrator.retriever"):
        with pytest.raises(EmbeddingUnavailable):
            embed_query_titan(
                sentinel_query,
                bedrock_client=_WrongSizeEmbedClient(),
                raise_on_error=True,
            )
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("bedrock_retried stage=embedding retry_attempts=2" in m for m in msgs)
    assert any(
        "pipeline_degraded stage=embedding error_class=InvalidEmbeddingSize "
        "error_code=none retry_attempts=2" in m
        for m in msgs
    )
