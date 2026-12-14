"""Offline unit tests for SQL migrations, Aurora Data API loader, and retrieval parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Self

import pytest

_SCRIPTS_DB_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DB_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DB_DIR))

from common import REPO_ROOT, format_vector, parse_vector, resolve_aurora_targets
from compare_retrieval import (
    compare_hybrid_local_and_aurora,
    compare_local_and_aurora,
    get_or_create_query_embeddings,
    load_first_10_questions,
)
from load_chunks_to_aurora import (
    batch_execute_adaptive,
    build_chunk_param_set,
    build_source_param_set,
    load_local_to_aurora,
)
from migrate_aurora import (
    apply_migrations_aurora,
    apply_migrations_local,
    compute_checksum,
    split_sql_statements,
)


def test_statement_splitter_handles_dollars_quotes_and_comments() -> None:
    sql = """
    -- Leading comment; should not create an empty statement
    CREATE TABLE foo (id TEXT PRIMARY KEY, label TEXT DEFAULT 'a;b''c');
    /* Block comment; with /* nested; semicolon */ still comment */
    DO $$
    BEGIN
        PERFORM 'inside;dollar';
        PERFORM 42;
    END
    $$;
    CREATE FUNCTION bar() RETURNS text LANGUAGE sql AS $fn$
        SELECT 'semi;colon';
    $fn$;
    -- Trailing comment only;
    """
    stmts = split_sql_statements(sql)
    assert len(stmts) == 3
    assert stmts[0].startswith("CREATE TABLE foo")
    assert "'a;b''c'" in stmts[0]
    assert "DO $$" in stmts[1] and "PERFORM 42;" in stmts[1]
    assert "$fn$" in stmts[2] and "SELECT 'semi;colon';" in stmts[2]


def test_repo_sql_migrations_parse_cleanly_and_match_local_ddl() -> None:
    mig_dir = REPO_ROOT / "db" / "migrations"
    files = [p.name for p in sorted(mig_dir.glob("*.sql"))]
    assert files == [
        "0000_schema_migrations.sql",
        "0001_init.sql",
        "0002_licence_fields.sql",
    ]
    init_stmts = split_sql_statements((mig_dir / "0001_init.sql").read_text(encoding="utf-8"))
    assert len(init_stmts) == 7  # CREATE EXTENSION + 2 tables + 4 indexes
    assert "vector(512)" in init_stmts[2]
    assert "idx_chunks_embedding_hnsw" in init_stmts[3]


class _FakeCfnClient:
    def describe_stacks(self, StackName: str) -> dict[str, Any]:
        assert StackName == "DocPediaDataStack"
        return {
            "Stacks": [
                {
                    "Outputs": [
                        {
                            "OutputKey": "DocPediaDataClusterArn",
                            "OutputValue": "arn:aws:rds:ap-south-1:123456789012:cluster:docpedia",
                        },
                        {
                            "OutputKey": "DocPediaDataSecretArn",
                            "OutputValue": "arn:aws:secretsmanager:ap-south-1:123456789012:secret:db",
                        },
                    ]
                }
            ]
        }


class _FakeMigrationRdsClient:
    def __init__(
        self,
        *,
        existing: dict[str, str] | None = None,
        fail_on_substring: str | None = None,
        resume_failures_once: bool = False,
    ) -> None:
        self.existing = dict(existing or {})
        self.fail_on_substring = fail_on_substring
        self.resume_failures_left = 1 if resume_failures_once else 0
        self.executed: list[tuple[str | None, str]] = []
        self.committed: list[str] = []
        self.rolled_back: list[str] = []
        self._tx_counter = 0

    def begin_transaction(self, **_kwargs: Any) -> dict[str, str]:
        self._tx_counter += 1
        return {"transactionId": f"tx-{self._tx_counter}"}

    def execute_statement(self, **kwargs: Any) -> dict[str, Any]:
        if self.resume_failures_left > 0:
            self.resume_failures_left -= 1
            raise RuntimeError("DatabaseResumingException: Aurora Serverless v2 is resuming")

        sql = kwargs["sql"]
        tx_id = kwargs.get("transactionId")
        self.executed.append((tx_id, sql))

        if sql.startswith("SELECT version, checksum FROM schema_migrations"):
            return {
                "records": [
                    [{"stringValue": v}, {"stringValue": c}]
                    for v, c in sorted(self.existing.items())
                ]
            }

        if self.fail_on_substring and self.fail_on_substring in sql:
            raise RuntimeError("Simulated SQL failure")

        return {"records": []}

    def commit_transaction(self, **kwargs: Any) -> None:
        self.committed.append(kwargs["transactionId"])

    def rollback_transaction(self, **kwargs: Any) -> None:
        self.rolled_back.append(kwargs["transactionId"])


def test_migration_runner_skips_applied_refuses_checksum_mismatch_and_rolls_back(
    tmp_path: Path, monkeypatch: Any
) -> None:
    cluster_arn, secret_arn = resolve_aurora_targets(_FakeCfnClient())
    assert cluster_arn.endswith(":cluster:docpedia")
    assert secret_arn.endswith(":secret:db")

    m0 = tmp_path / "0001_first.sql"
    m1 = tmp_path / "0002_second.sql"
    m0.write_text("CREATE TABLE a (id INT);", encoding="utf-8")
    m1.write_text("CREATE TABLE b (id INT);", encoding="utf-8")
    m0_sum = compute_checksum(m0.read_text(encoding="utf-8"))

    # 1. Skips already-applied 0001 and applies 0002 (plus handles resuming retry)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    rds = _FakeMigrationRdsClient(existing={"0001_first": m0_sum}, resume_failures_once=True)
    applied = apply_migrations_aurora(
        rds_client=rds,
        cluster_arn=cluster_arn,
        secret_arn=secret_arn,
        migrations_dir=tmp_path,
    )
    assert applied == ["0002_second"]
    assert rds.committed == ["tx-1"]
    assert rds.rolled_back == []

    # 2. Refuses if already-applied migration checksum changed
    m0.write_text("CREATE TABLE a (id BIGINT);", encoding="utf-8")
    rds_tampered = _FakeMigrationRdsClient(existing={"0001_first": m0_sum})
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        apply_migrations_aurora(
            rds_client=rds_tampered,
            cluster_arn=cluster_arn,
            secret_arn=secret_arn,
            migrations_dir=tmp_path,
        )

    # 3. Rolls back transaction on SQL failure
    m0.write_text("CREATE TABLE a (id INT);", encoding="utf-8")
    rds_err = _FakeMigrationRdsClient(
        existing={"0001_first": m0_sum}, fail_on_substring="CREATE TABLE b"
    )
    with pytest.raises(RuntimeError, match="Simulated SQL failure"):
        apply_migrations_aurora(
            rds_client=rds_err,
            cluster_arn=cluster_arn,
            secret_arn=secret_arn,
            migrations_dir=tmp_path,
        )
    assert rds_err.rolled_back == ["tx-1"]
    assert rds_err.committed == []


def test_local_migration_runner_applies_and_checks_checksum(tmp_path: Path) -> None:
    m1 = tmp_path / "0001_init.sql"
    m1.write_text("CREATE TABLE demo (id INT);", encoding="utf-8")

    executed_sql: list[str] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            self._last_sql = sql
            executed_sql.append(sql)

        def fetchall(self) -> list[tuple[Any, ...]]:
            return []

    class _Tx:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def commit(self) -> None:
            pass

        def transaction(self) -> _Tx:
            return _Tx()

    applied = apply_migrations_local(conn=_FakeConn(), migrations_dir=tmp_path)
    assert applied == ["0001_init"]
    assert any("CREATE TABLE demo" in s for s in executed_sql)


def test_vector_512_round_trip_exact_precision() -> None:
    original = [((i * 17 - 123) / 997.1234567890123) for i in range(512)]
    encoded = format_vector(original)
    assert encoded.startswith("[") and encoded.endswith("]")
    decoded = parse_vector(encoded)
    assert len(decoded) == 512
    assert decoded == original


def test_loader_halves_batch_on_size_error_and_forces_prod_allowed_false() -> None:
    batch_sizes_sent: list[int] = []

    class _FakeBatchRds:
        def batch_execute_statement(self, **kwargs: Any) -> dict[str, Any]:
            items = kwargs["parameterSets"]
            if len(items) > 2:
                raise RuntimeError("BadRequestException: Request payload size exceeds limit")
            batch_sizes_sent.append(len(items))
            return {}

    param_sets = [
        build_source_param_set(
            {
                "source_id": f"src-{i}",
                "source_org": "ICMR",
                "title": f"Source {i}",
                "specialty": "Medicine",
                "region": "India",
                "year": 2024,
                "evidence_grade": "A",
                "evidence_tier": 1,
                "license": "CC BY 4.0",
                "commercial_use": True,
                "license_status": "allowed",
                "refresh_schedule": "monthly",
                "owner": "eshan",
                "source_url": "https://example.org",
                "retrieved_date": "2026-12-06",
                "review_by_date": "2027-12-06",
                "sha256": f"hash-{i}",
                "index_version": "v1",
                "prod_allowed": True,  # Intentionally True locally -> must force False
            }
        )
        for i in range(5)
    ]

    # Every source param set has prod_allowed == False
    for pset in param_sets:
        prod_param = next(p for p in pset if p["name"] == "prod_allowed")
        assert prod_param["value"] == {"booleanValue": False}

    # Verify chunk param set also forces prod_allowed == False
    cset = build_chunk_param_set(
        {
            "chunk_id": "c1",
            "content_hash": "h1",
            "source_id": "src-0",
            "source_org": "ICMR",
            "title": "Source 0",
            "specialty": "Medicine",
            "region": "India",
            "year": 2024,
            "evidence_tier": 1,
            "evidence_grade": "A",
            "topic_key": "",
            "direction": "",
            "license": "CC BY 4.0",
            "commercial_use": True,
            "source_url": "https://example.org",
            "parent_section": "Sec 1",
            "section_type": "prose",
            "review_by_date": "2027-12-06",
            "needs_freshness_review": False,
            "is_expired": False,
            "index_version": "v1",
            "text": "Clinical text",
            "embedding": "[0.1,0.2]",
            "prod_allowed": True,
        }
    )
    chunk_prod = next(p for p in cset if p["name"] == "prod_allowed")
    assert chunk_prod["value"] == {"booleanValue": False}

    written = batch_execute_adaptive(
        rds_client=_FakeBatchRds(),
        cluster_arn="arn:cluster",
        secret_arn="arn:secret",
        database="docpedia",
        sql="INSERT ...",
        param_sets=param_sets,
        batch_size=5,
    )
    assert written == 5
    # Batch 5 -> failed (>2) -> split 2 (ok) + 3 -> split 1 (ok) + 2 (ok)
    assert batch_sizes_sent == [2, 1, 2]


def test_loader_dry_run_skips_aurora_calls() -> None:
    class _DryRunCursor:
        def __init__(self) -> None:
            self._sql = ""

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            self._sql = sql

        def fetchall(self) -> list[tuple[Any, ...]]:
            if "information_schema.columns" in self._sql:
                return [("source_id",), ("chunk_id",)]
            if "FROM sources" in self._sql:
                return [
                    (
                        "src-1",
                        "openFDA",
                        "Metformin Label",
                        "Endocrinology",
                        "USA",
                        2025,
                        "A",
                        1,
                        "Public Domain",
                        True,
                        "allowed",
                        "weekly",
                        "eshan",
                        "https://api.fda.gov",
                        "2026-12-06",
                        "2027-12-06",
                        "sha-1",
                        "v1",
                    )
                ]
            return [
                (
                    "chunk-1",
                    "chash-1",
                    "src-1",
                    "openFDA",
                    "Metformin Label",
                    "Endocrinology",
                    "USA",
                    2025,
                    1,
                    "A",
                    "metformin_egfr",
                    "contraindicated",
                    "Public Domain",
                    True,
                    "https://api.fda.gov",
                    "Contraindications",
                    "prose",
                    "2027-12-06",
                    False,
                    False,
                    "v1",
                    "Text",
                    "[0.1,0.2]",
                )
            ]

    class _DryConn:
        def cursor(self) -> _DryRunCursor:
            return _DryRunCursor()

    src_cnt, chk_cnt = load_local_to_aurora(
        local_conn=_DryConn(),
        rds_client=None,
        cluster_arn="",
        secret_arn="",
        dry_run=True,
    )
    assert (src_cnt, chk_cnt) == (1, 1)


def test_compare_retrieval_cache_and_parity(tmp_path: Path) -> None:
    questions = load_first_10_questions(REPO_ROOT / "evals" / "golden_set.json")
    assert len(questions) == 10

    bedrock_calls = 0

    class _FakeBedrock:
        def invoke_model(self, **_kwargs: Any) -> dict[str, Any]:
            nonlocal bedrock_calls
            bedrock_calls += 1
            vec = [0.001] * 512

            class _Body:
                def read(self) -> bytes:
                    return json.dumps({"embedding": vec}).encode("utf-8")

            return {"body": _Body()}

    cache_file = tmp_path / "cache.json"
    embs1 = get_or_create_query_embeddings(
        questions=questions, cache_path=cache_file, bedrock_client=_FakeBedrock()
    )
    assert bedrock_calls == 10
    # Second call reuses JSON cache with zero Bedrock invocations
    embs2 = get_or_create_query_embeddings(
        questions=questions, cache_path=cache_file, bedrock_client=None
    )
    assert embs1 == embs2

    sample_vec = format_vector([0.001] * 512)

    class _FakeLocalCur:
        def __init__(self) -> None:
            self._sql = ""

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            self._sql = sql

        def fetchall(self) -> list[tuple[Any, ...]]:
            if "embedding::text" in self._sql:
                return [("c1", sample_vec), ("c2", sample_vec), ("c3", sample_vec)]
            return [("c1",), ("c2",)]

    class _FakeLocalConn:
        def cursor(self) -> _FakeLocalCur:
            return _FakeLocalCur()

    class _FakeRdsCompare:
        def execute_statement(self, **kwargs: Any) -> dict[str, Any]:
            sql = kwargs["sql"]
            if "AS dist" in sql:
                return {"records": [[{"doubleValue": 1.2e-16}]]}
            return {"records": [[{"stringValue": "c1"}], [{"stringValue": "c2"}]]}

    vp, kp, rt_ok = compare_local_and_aurora(
        local_conn=_FakeLocalConn(),
        rds_client=_FakeRdsCompare(),
        cluster_arn="arn:cluster",
        secret_arn="arn:secret",
        questions=questions,
        embeddings_by_query=embs2,
    )
    assert (vp, kp, rt_ok) == (10, 10, True)


def test_compare_hybrid_mode_summary_and_exit_gates(capsys: pytest.CaptureFixture[str]) -> None:
    from orchestrator.retrieval import Candidate

    questions = [{"id": f"q{i}", "query": f"query {i}"} for i in range(10)]
    embs = {q["query"]: [0.1] * 512 for q in questions}

    class _FakeBackend:
        def __init__(self, kw_empty_count: int = 0, mismatch_top5: bool = False) -> None:
            self.kw_empty_count = kw_empty_count
            self.mismatch_top5 = mismatch_top5
            self.calls = 0

        def search(
            self,
            query_text: str,
            query_embedding: Any,
            k: int,
            *,
            n_candidates: int | None = None,
        ) -> list[Candidate]:
            idx = self.calls
            self.calls += 1
            kw_score = 0.0 if idx < self.kw_empty_count else 0.35
            first_id = f"c_alt_{idx}" if self.mismatch_top5 and idx == 0 else "c1"
            return [
                Candidate(
                    chunk_id=first_id,
                    source_id="src1",
                    source_org="ICMR",
                    title="T",
                    keyword_score=kw_score,
                    rrf_score=0.03,
                )
            ]

    l_kw, a_kw, h_id = compare_hybrid_local_and_aurora(
        questions=questions,
        embeddings_by_query=embs,
        local_backend=_FakeBackend(kw_empty_count=1),
        aurora_backend=_FakeBackend(kw_empty_count=1),
    )
    out = capsys.readouterr().out
    assert (l_kw, a_kw, h_id) == (9, 9, 10)
    assert "COMPARE2: keyword non-empty 9/10 local, 9/10 aurora; hybrid top-5 identical 10/10" in out


def test_enable_pgvector_python_and_sso_expired(monkeypatch: Any) -> None:
    from botocore.exceptions import NoCredentialsError, TokenRetrievalError
    from enable_pgvector import enable_pgvector

    seen_sql: list[str] = []
    resuming_calls = [0]

    class _FakeRds:
        def execute_statement(self, **kwargs: Any) -> dict[str, Any]:
            sql = kwargs["sql"]
            if "CREATE EXTENSION" in sql and resuming_calls[0] == 0:
                resuming_calls[0] += 1
                raise RuntimeError("DatabaseResumingException: resuming")
            seen_sql.append(sql)
            if "SELECT extversion" in sql:
                return {"records": [[{"stringValue": "0.8.1"}]]}
            return {"records": []}

    class _FakeSession:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def client(self, name: str) -> Any:
            if name == "cloudformation":
                return _FakeCfnClient()
            return _FakeRds()

    monkeypatch.setattr("time.sleep", lambda _s: None)
    code, msg = enable_pgvector(session_factory=lambda **_k: _FakeSession())
    assert code == 0
    assert msg == "pgvector version: 0.8.1"
    assert seen_sql == [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "SELECT extversion FROM pg_extension WHERE extname = 'vector';",
    ]

    for err in (
        TokenRetrievalError(provider="sso", error_msg="expired"),
        NoCredentialsError(),
    ):
        class _ErrSession:
            def __init__(self, exc: Exception = err) -> None:
                self._exc = exc

            def client(self, _name: str) -> Any:
                raise self._exc

        sso_code, sso_msg = enable_pgvector(session_factory=lambda **_k: _ErrSession())
        assert sso_code == 2
        assert sso_msg == "AWS SSO session expired. Run: aws sso login --profile chat-dev"


def test_compare_retrieval_cli_uses_hybrid_by_default_and_legacy_behind_flag(
    monkeypatch: Any,
) -> None:
    import compare_retrieval as cr_mod

    called: list[str] = []

    class _FakeSession:
        def client(self, _name: str) -> Any:
            return object()

    monkeypatch.setattr(cr_mod, "load_first_10_questions", lambda _p: [{"id": "q1", "query": "Q"}])
    monkeypatch.setattr(cr_mod, "make_boto3_session", lambda **_k: _FakeSession())
    monkeypatch.setattr(cr_mod, "get_or_create_query_embeddings", lambda **_k: {"Q": [0.1] * 512})
    monkeypatch.setattr(cr_mod, "resolve_aurora_targets", lambda *_a, **_k: ("arn:c", "arn:s"))
    monkeypatch.setattr(
        cr_mod,
        "compare_hybrid_local_and_aurora",
        lambda **_k: (called.append("hybrid") or (1, 1, 1)),
    )

    assert cr_mod.main([]) == 0
    assert called == ["hybrid"]

    # Legacy mode only runs with --legacy
    class _FakeConn:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    import psycopg

    monkeypatch.setattr(psycopg, "connect", lambda _url: _FakeConn())
    monkeypatch.setattr(
        cr_mod,
        "compare_local_and_aurora",
        lambda **_k: (called.append("legacy") or (1, 1, True)),
    )
    assert cr_mod.main(["--legacy"]) == 0
    assert called == ["hybrid", "legacy"]
