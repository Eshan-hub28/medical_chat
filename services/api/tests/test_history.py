"""Tests for per-doctor server-side chat history (`/history`, DynamoDB & SQLite mirrors)."""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

from app.auth import get_current_doctor
from app.config import Settings
from app.history_store import (
    CHAT_HISTORY_RETENTION_SECONDS,
    MAX_ANSWER_BYTES,
    DynamoChatHistoryStore,
    SqliteChatHistoryStore,
    _dynamodb_boto_config,
    cap_answer_bytes,
    strip_patient_context,
)
from app.main import create_app
from app.models import DoctorIdentity
from app.repository import SqliteDoctorAuthRepository
from app.stream_main import create_stream_app

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import CitationMetadata  # noqa: E402
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402
from orchestrator.retriever import HybridRetriever  # noqa: E402


class _MockHistoryBedrock:
    def __init__(self, answer_text: str) -> None:
        self.answer_text = answer_text

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        if "system" not in kwargs:
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "text": (
                                    '{"intent":"clinical_qa",'
                                    '"specialty":"diabetology",'
                                    '"entities":["SECRET_CLASSIFIER_ENTITY"]}'
                                )
                            }
                        ]
                    }
                }
            }
        return {"output": {"message": {"content": [{"text": self.answer_text}]}}}

    def converse_stream(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": self.answer_text}}},
            ]
        }


def _seed_doctor(
    repo: SqliteDoctorAuthRepository,
    sub: str,
    status_target: str = "VERIFIED",
) -> DoctorIdentity:
    repo.submit_verification(
        sub=sub,
        email=f"{sub}@clinic.in",
        full_name=f"Dr. {sub}",
        nmc_registration_no="KMC-44411",
        state_medical_council="Karnataka Medical Council",
        specialty="General / Internal Medicine",
    )
    if status_target == "VERIFIED":
        repo.apply_decision(
            target_sub=sub,
            reviewer_sub="admin-1",
            decision="VERIFIED",
            reason="Verified",
        )
        return DoctorIdentity(sub=sub, email=f"{sub}@clinic.in", groups=["VerifiedDoctor"])
    if status_target == "REJECTED":
        repo.apply_decision(
            target_sub=sub,
            reviewer_sub="admin-1",
            decision="REJECTED",
            reason="Revoked",
        )
    return DoctorIdentity(sub=sub, email=f"{sub}@clinic.in", groups=[])


def _chunk(cid: str = "c1") -> CitationMetadata:
    return CitationMetadata(
        chunk_id=cid,
        source_id="src-1",
        source_org="openFDA",
        title="Metformin Hydrochloride Label",
        year=2025,
        evidence_tier=1,
        source_url="https://api.fda.gov/metformin",
        parent_section="Contraindications",
        license="Public Domain",
        commercial_use=True,
        needs_freshness_review=False,
        is_expired=False,
        text="SECRET_PASSAGE_TEXT_NEVER_STORED",
        region="USA",
        score=0.9,
    )


def _build_apps(
    tmp_path: Path,
    *,
    answer_text: str = "Use metformin 500 mg daily [c1].\nGive 999 mg uncited.",
) -> tuple[SqliteDoctorAuthRepository, SqliteChatHistoryStore, Any, Any, dict[str, DoctorIdentity]]:
    db_file = str(tmp_path / "hist.db")
    repo = SqliteDoctorAuthRepository(db_file)
    history = SqliteChatHistoryStore(db_file)
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=lambda _q, _k: ([_chunk()], "pgvector-v1")),
        bedrock_client=_MockHistoryBedrock(answer_text),
        enable_diagnosis_cds=False,
    )
    current_user: dict[str, DoctorIdentity] = {
        "doc": DoctorIdentity(sub="seed", email="seed@clinic.in", groups=["VerifiedDoctor"])
    }
    api_app = create_app(Settings(), repository=repo, orchestrator=orch, history_store=history)
    stream_app = create_stream_app(
        Settings(), repository=repo, orchestrator=orch, history_store=history
    )
    api_app.dependency_overrides[get_current_doctor] = lambda: current_user["doc"]
    stream_app.dependency_overrides[get_current_doctor] = lambda: current_user["doc"]
    return repo, history, api_app, stream_app, current_user


def test_history_owner_isolation_doctor_a_cannot_read_or_delete_doctor_b_conv(
    tmp_path: Path,
) -> None:
    repo, _hist, api_app, _stream_app, current = _build_apps(tmp_path)
    doc_a = _seed_doctor(repo, "doc-a", "VERIFIED")
    doc_b = _seed_doctor(repo, "doc-b", "VERIFIED")
    client = TestClient(api_app)

    conv_b = str(uuid4())
    current["doc"] = doc_b
    res_b = client.post(
        "/clinical/chat",
        json={"query": "Metformin dosing", "conv_id": conv_b, "stream": False},
    )
    assert res_b.status_code == 200
    assert res_b.json()["conv_id"] == conv_b
    assert res_b.json()["history_saved"] is True

    # Doctor A cannot list, read, or delete Doctor B's conversation
    current["doc"] = doc_a
    assert client.get("/history").json()["conversations"] == []
    assert client.get(f"/history/{conv_b}").status_code == 404
    assert client.delete(f"/history/{conv_b}").json() == {"deleted_count": 0}
    assert client.delete("/history").json() == {"deleted_count": 0}

    # Doctor B's history remains intact
    current["doc"] = doc_b
    detail = client.get(f"/history/{conv_b}")
    assert detail.status_code == 200
    assert detail.json()["conversation"]["conv_id"] == conv_b
    assert len(detail.json()["turns"]) == 1


def test_history_verified_only_reads_vs_signed_in_owner_deletes(tmp_path: Path) -> None:
    repo, _hist, api_app, _stream_app, current = _build_apps(tmp_path)
    doc_verified = _seed_doctor(repo, "doc-v", "VERIFIED")
    client = TestClient(api_app)

    conv_id = str(uuid4())
    current["doc"] = doc_verified
    assert (
        client.post(
            "/clinical/chat",
            json={"query": "Metformin dosing", "conv_id": conv_id, "stream": False},
        ).status_code
        == 200
    )

    # Simulate revocation -> REJECTED + no VerifiedDoctor group
    repo.apply_decision(
        target_sub=doc_verified.sub,
        reviewer_sub="admin-1",
        decision="REVOKE",
        reason="Annual expiry",
    )
    revoked_identity = DoctorIdentity(sub=doc_verified.sub, email=doc_verified.email, groups=[])
    current["doc"] = revoked_identity

    # Reads require verified doctor (403)
    assert client.get("/history").status_code == 403
    assert client.get(f"/history/{conv_id}").status_code == 403

    # Owner deletes remain allowed for any signed-in owner (DPDP erasure)
    del_one = client.delete(f"/history/{conv_id}")
    assert del_one.status_code == 200
    assert del_one.json()["deleted_count"] == 2

    del_all = client.delete("/history")
    assert del_all.status_code == 200
    assert del_all.json() == {"deleted_count": 0}


def test_history_stores_gated_only_no_passage_text_no_pii_50kb_cap_and_90d_ttl(
    tmp_path: Path,
) -> None:
    repo, hist, api_app, stream_app, current = _build_apps(tmp_path)
    doc = _seed_doctor(repo, "doc-gated", "VERIFIED")
    current["doc"] = doc
    stream_client = TestClient(stream_app)
    api_client = TestClient(api_app)

    conv_id = str(uuid4())
    resp = stream_client.post(
        "/api/chat/stream",
        json={"query": "Metformin eGFR check", "conv_id": conv_id},
    )
    assert resp.status_code == 200
    assert f'"conv_id": "{conv_id}"' in resp.text
    assert '"history_saved": true' in resp.text

    detail = api_client.get(f"/history/{conv_id}").json()
    turn = detail["turns"][0]
    assert "999 mg" not in turn["answer_text"]
    assert "[Removed: dose statement without a cited source]" in turn["answer_text"]
    assert turn["cited_chunk_ids"] == ["c1"]
    assert "uncited_dose_removed" in turn["honesty_flag_codes"]
    assert "SECRET_CLASSIFIER_ENTITY" not in str(detail)
    assert "SECRET_PASSAGE_TEXT_NEVER_STORED" not in str(detail)
    assert doc.email not in str(detail)
    assert "KMC-44411" not in str(detail)
    assert turn["citations"][0]["chunk_id"] == "c1"
    assert turn["citations"][0]["license"] == "Public Domain"
    assert "text" not in turn["citations"][0]

    now_epoch = int(datetime.now(UTC).timestamp())
    conv_exp_diff = (
        detail["conversation"]["expires_at"] - now_epoch
    ) - CHAT_HISTORY_RETENTION_SECONDS
    turn_exp_diff = (turn["expires_at"] - now_epoch) - CHAT_HISTORY_RETENTION_SECONDS
    assert abs(conv_exp_diff) < 60
    assert abs(turn_exp_diff) < 60

    # 50 KB UTF-8 cap check
    huge_text = "अ" * 30_000  # > 50 KB in UTF-8
    capped = cap_answer_bytes(huge_text)
    assert len(capped.encode("utf-8")) <= MAX_ANSWER_BYTES
    assert capped.endswith("[truncated for storage]")


def test_history_bad_conv_id_returns_422(tmp_path: Path) -> None:
    repo, _hist, api_app, stream_app, current = _build_apps(tmp_path)
    current["doc"] = _seed_doctor(repo, "doc-422", "VERIFIED")
    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)

    for bad_id in ("not-a-uuid", "11111111-1111-1111-1111-111111111111", "conv_123"):
        assert (
            api_client.post(
                "/clinical/chat",
                json={"query": "Metformin", "conv_id": bad_id, "stream": False},
            ).status_code
            == 422
        )
        assert (
            stream_client.post(
                "/api/chat/stream",
                json={"query": "Metformin", "conv_id": bad_id},
            ).status_code
            == 422
        )
        assert api_client.get(f"/history/{bad_id}").status_code == 422
        assert api_client.delete(f"/history/{bad_id}").status_code == 422


def test_history_write_failure_does_not_break_answer_and_no_phi_logged(
    tmp_path: Path,
    caplog: Any,
) -> None:
    repo, _hist, api_app, stream_app, current = _build_apps(
        tmp_path,
        answer_text="UNIQUE_CLINICAL_ANSWER_SENTINEL [c1].",
    )
    current["doc"] = _seed_doctor(repo, "doc-fail", "VERIFIED")

    class _FailingStore:
        def save_turn(self, **_kwargs: Any) -> Any:
            raise RuntimeError("DynamoDB write failed with sensitive context")

        def list_conversations(self, **_kwargs: Any) -> Any:
            raise RuntimeError("read fail")

        def get_conversation(self, **_kwargs: Any) -> Any:
            return None

        def delete_conversation(self, **_kwargs: Any) -> int:
            return 0

        def delete_all_history(self, **_kwargs: Any) -> int:
            return 0

    api_app.state.chat_history_store = _FailingStore()
    stream_app.state.chat_history_store = _FailingStore()

    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)

    with caplog.at_level(logging.DEBUG):
        json_res = api_client.post(
            "/clinical/chat",
            json={"query": "UNIQUE_CLINICAL_QUERY_SENTINEL", "stream": False},
        )
        sse_res = stream_client.post(
            "/api/chat/stream",
            json={"query": "UNIQUE_CLINICAL_QUERY_SENTINEL"},
        )

    assert json_res.status_code == 200
    assert json_res.json()["history_saved"] is False
    assert "UNIQUE_CLINICAL_ANSWER_SENTINEL" in json_res.json()["answer"]

    assert sse_res.status_code == 200
    assert '"history_saved": false' in sse_res.text
    assert "UNIQUE_CLINICAL_ANSWER_SENTINEL" in sse_res.text

    assert "history_write_failed error_class=RuntimeError" in caplog.text
    assert "UNIQUE_CLINICAL_QUERY_SENTINEL" not in caplog.text
    assert "UNIQUE_CLINICAL_ANSWER_SENTINEL" not in caplog.text


def test_no_question_or_answer_text_logged_across_happy_paths(
    tmp_path: Path,
    caplog: Any,
) -> None:
    repo, _hist, api_app, stream_app, current = _build_apps(
        tmp_path,
        answer_text="SAFE_LOG_ANSWER_SENTINEL [c1].",
    )
    current["doc"] = _seed_doctor(repo, "doc-log", "VERIFIED")
    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)
    cid = str(uuid4())

    with caplog.at_level(logging.DEBUG):
        assert (
            stream_client.post(
                "/api/chat/stream",
                json={"query": "SAFE_LOG_QUERY_SENTINEL", "conv_id": cid},
            ).status_code
            == 200
        )
        assert (
            api_client.post(
                "/clinical/chat",
                json={"query": "SAFE_LOG_QUERY_SENTINEL", "conv_id": cid, "stream": False},
            ).status_code
            == 200
        )
        assert api_client.get("/history").status_code == 200
        assert api_client.get(f"/history/{cid}").status_code == 200
        assert api_client.delete(f"/history/{cid}").status_code == 200
        assert api_client.delete("/history").status_code == 200

    assert "SAFE_LOG_QUERY_SENTINEL" not in caplog.text
    assert "SAFE_LOG_ANSWER_SENTINEL" not in caplog.text


def test_delete_all_writes_one_history_deleted_audit_row(tmp_path: Path) -> None:
    repo, _hist, api_app, _stream_app, current = _build_apps(tmp_path)
    doc = _seed_doctor(repo, "doc-del-audit", "VERIFIED")
    current["doc"] = doc
    client = TestClient(api_app)

    cid = str(uuid4())
    client.post(
        "/clinical/chat",
        json={"query": "Sensitive clinical question", "conv_id": cid, "stream": False},
    )
    del_resp = client.delete("/history")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted_count"] == 2

    audits = [e for e in repo.list_audit_events(doc.sub) if e.event_type == "HISTORY_DELETED"]
    assert len(audits) == 1
    assert audits[0].deleted_count == 2
    assert audits[0].result == "deleted_count=2"
    assert "Sensitive clinical question" not in audits[0].model_dump_json()


def test_dynamo_chat_history_store_pagination_ttl_filter_and_batch_chunking() -> None:
    cfg = _dynamodb_boto_config()
    assert cfg.retries["max_attempts"] == 2
    assert cfg.connect_timeout == 2
    assert cfg.read_timeout == 3

    now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    now_epoch = int(now.timestamp())
    expired_epoch = int((now - timedelta(days=1)).timestamp())
    valid_epoch = int((now + timedelta(days=90)).timestamp())

    batch_sizes: list[int] = []
    batch_calls = [0]

    class _FakeTable:
        def __init__(self) -> None:
            self.update_calls: list[dict[str, Any]] = []
            self.put_calls: list[dict[str, Any]] = []
            self.query_pages = 0

        def update_item(self, **kwargs: Any) -> dict[str, Any]:
            self.update_calls.append(kwargs)
            return {
                "Attributes": {
                    "turn_count": 1,
                    "created_at": "2026-12-09T12:00:00.000000Z",
                    "title": "Q",
                }
            }

        def put_item(self, **kwargs: Any) -> dict[str, Any]:
            self.put_calls.append(kwargs)
            return {}

        def get_item(self, **kwargs: Any) -> dict[str, Any]:
            sk = kwargs["Key"]["item_sk"]
            if sk.endswith("expired"):
                return {
                    "Item": {
                        "sub": "u1",
                        "item_sk": sk,
                        "conv_id": "expired",
                        "title": "Old",
                        "specialty": "Medicine",
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "turn_count": 1,
                        "expires_at": expired_epoch,
                    }
                }
            return {
                "Item": {
                    "sub": "u1",
                    "item_sk": sk,
                    "conv_id": "alive",
                    "title": "Alive",
                    "specialty": "Medicine",
                    "created_at": "2026-12-09T00:00:00Z",
                    "updated_at": "2026-12-09T00:00:00Z",
                    "turn_count": 1,
                    "expires_at": valid_epoch,
                }
            }

        def query(self, **kwargs: Any) -> dict[str, Any]:
            expr = kwargs.get("ExpressionAttributeValues", {})
            prefix = expr.get(":p")
            if prefix == "CONV#":
                # Simulate 2 DynamoDB pages with one expired and one valid header
                if "ExclusiveStartKey" not in kwargs:
                    return {
                        "Items": [
                            {
                                "sub": "u1",
                                "item_sk": "CONV#expired",
                                "conv_id": "expired",
                                "title": "Expired Chat",
                                "specialty": "Medicine",
                                "created_at": "2026-01-01T00:00:00Z",
                                "updated_at": "2026-01-01T00:00:00Z",
                                "turn_count": 1,
                                "expires_at": expired_epoch,
                            }
                        ],
                        "LastEvaluatedKey": {"sub": "u1", "item_sk": "CONV#expired"},
                    }
                return {
                    "Items": [
                        {
                            "sub": "u1",
                            "item_sk": "CONV#alive",
                            "conv_id": "alive",
                            "title": "Alive Chat",
                            "specialty": "Medicine",
                            "created_at": "2026-12-09T00:00:00Z",
                            "updated_at": "2026-12-09T00:00:00Z",
                            "turn_count": 1,
                            "expires_at": valid_epoch,
                        }
                    ]
                }
            if prefix == "TURN#alive#":
                return {
                    "Items": [
                        {
                            "sub": "u1",
                            "item_sk": "TURN#alive#t1#0001",
                            "conv_id": "alive",
                            "turn_id": "t1",
                            "question_text": "Q",
                            "answer_text": "A [c1]",
                            "citations": [],
                            "cited_chunk_ids": ["c1"],
                            "honesty_flag_codes": [],
                            "red_flag_category": None,
                            "index_version": "pgv1",
                            "truncated": False,
                            "fallback_used": False,
                            "created_at": "2026-12-09T00:00:00Z",
                            "expires_at": valid_epoch,
                        }
                    ]
                }
            # Delete all keys: simulate 60 items across 2 query pages
            if "ExclusiveStartKey" not in kwargs:
                return {
                    "Items": [{"sub": "u1", "item_sk": f"TURN#k#{i:02d}"} for i in range(30)],
                    "LastEvaluatedKey": {"sub": "u1", "item_sk": "TURN#k#29"},
                }
            return {"Items": [{"sub": "u1", "item_sk": f"TURN#k#{i:02d}"} for i in range(30, 60)]}

    class _FakeResource:
        def __init__(self) -> None:
            self._t = _FakeTable()

        def Table(self, _name: str) -> _FakeTable:
            return self._t

        def batch_write_item(
            self, *, RequestItems: dict[str, list[dict[str, Any]]]
        ) -> dict[str, Any]:
            items = RequestItems["hist-tbl"]
            batch_sizes.append(len(items))
            batch_calls[0] += 1
            if batch_calls[0] == 1:
                # Return 2 unprocessed items on first batch call to exercise retry backoff
                return {"UnprocessedItems": {"hist-tbl": items[-2:]}}
            return {}

    sleeps: list[float] = []
    store = DynamoChatHistoryStore(
        table_name="hist-tbl",
        region_name="ap-south-1",
        ddb_resource=_FakeResource(),
        sleep_fn=sleeps.append,
    )

    listed = store.list_conversations(sub="u1", now_epoch=now_epoch)
    assert [c.conv_id for c in listed.conversations] == ["alive"]
    assert store.get_conversation(sub="u1", conv_id="expired", now_epoch=now_epoch) is None
    alive_detail = store.get_conversation(sub="u1", conv_id="alive", now_epoch=now_epoch)
    assert alive_detail is not None and len(alive_detail.turns) == 1

    deleted = store.delete_all_history(sub="u1")
    assert deleted == 60
    # Chunks of 25, 2 (retried unprocessed), 25, 10
    assert batch_sizes == [25, 2, 25, 10]
    assert sleeps == [0.05]


def test_history_strips_patient_context_from_question_and_title_on_stream_and_clinical_paths(
    tmp_path: Path,
) -> None:
    repo, _hist, api_app, stream_app, current = _build_apps(tmp_path)
    doc = _seed_doctor(repo, "doc-ctx", "VERIFIED")
    current["doc"] = doc
    api_client = TestClient(api_app)
    stream_client = TestClient(stream_app)

    typed_question = "Metformin contraindications in renal impairment?"
    full_payload_query = (
        "[Patient context: Age 64y; Sex female; Weight 68 kg; Pregnant; "
        "eGFR 28 mL/min/1.73m2; Allergies: Penicillin; Current meds: Atorvastatin 20 mg] "
        f"{typed_question}"
    )
    forbidden_fragments = (
        "Age 64",
        "female",
        "Weight 68",
        "Pregnant",
        "eGFR 28",
        "Penicillin",
        "Atorvastatin",
    )

    conv_stream = str(uuid4())
    conv_json = str(uuid4())
    conv_clinical_sse = str(uuid4())

    assert (
        stream_client.post(
            "/api/chat/stream",
            json={"query": full_payload_query, "conv_id": conv_stream},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            "/clinical/chat",
            json={"query": full_payload_query, "conv_id": conv_json, "stream": False},
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            "/clinical/chat",
            json={"query": full_payload_query, "conv_id": conv_clinical_sse, "stream": True},
        ).status_code
        == 200
    )

    for cid in (conv_stream, conv_json, conv_clinical_sse):
        detail = api_client.get(f"/history/{cid}").json()
        assert detail["conversation"]["title"] == typed_question
        assert detail["turns"][0]["question_text"] == typed_question
        serialized = str(detail)
        for fragment in forbidden_fragments:
            assert fragment not in serialized

    assert (
        strip_patient_context("<patient_context>Age 40</patient_context>\nWhat is the dose?")
        == "What is the dose?"
    )
    assert strip_patient_context("Patient context: Weight 50 kg\nNext line") == "Next line"


def test_json_path_stores_citations_without_passage_text(tmp_path: Path) -> None:
    repo, _hist, api_app, _stream_app, current = _build_apps(tmp_path)
    current["doc"] = _seed_doctor(repo, "doc-json-cite", "VERIFIED")
    client = TestClient(api_app)
    conv_id = str(uuid4())

    resp = client.post(
        "/clinical/chat",
        json={"query": "Metformin eGFR cutoff", "conv_id": conv_id, "stream": False},
    )
    assert resp.status_code == 200
    assert resp.json()["history_saved"] is True

    detail = client.get(f"/history/{conv_id}").json()
    cites = detail["turns"][0]["citations"]
    assert len(cites) == 1
    assert cites[0]["chunk_id"] == "c1"
    assert cites[0]["license"] == "Public Domain"
    assert "text" not in cites[0]
    assert "SECRET_PASSAGE_TEXT_NEVER_STORED" not in str(detail)
