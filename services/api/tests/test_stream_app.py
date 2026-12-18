"""Unit tests for streaming Lambda FastAPI app (`/api/chat/health`, `/api/chat/stream`)."""

from __future__ import annotations

import io
import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.auth import require_verified_doctor
from app.config import Settings
from app.repository import SqliteDoctorAuthRepository
from app.stream_main import _configure_root_warning_logging, create_stream_app

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import RETRIEVAL_UNAVAILABLE_TEXT, CitationMetadata  # noqa: E402
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402
from orchestrator.retrieval import KnowledgeBaseWaking  # noqa: E402
from orchestrator.retriever import HybridRetriever  # noqa: E402


class _MockBedrock:
    def converse(self, **kwargs: Any) -> dict[str, Any]:
        if "system" not in kwargs:
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "text": (
                                    '{"intent":"clinical_qa",'
                                    '"specialty":"medicine","entities":[]}'
                                )
                            }
                        ]
                    }
                }
            }
        return {"output": {"message": {"content": [{"text": "Use metformin [c1]."}]}}}

    def converse_stream(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": "Use metformin 500 mg [c1].\n"}}},
                {"contentBlockDelta": {"delta": {"text": "Monitor eGFR < 30 without cite."}}},
            ]
        }


def _parse_sse(raw: str) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for blk in raw.strip().split("\n\n"):
        if not blk.strip():
            continue
        ev, data_lines = "", []
        for ln in blk.splitlines():
            if ln.startswith("event:"):
                ev = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln.split(":", 1)[1].strip())
        if ev and data_lines:
            out.append((ev, json.loads("\n".join(data_lines))))
    return out


def test_stream_app_route_walk_enforces_verified_doctor_except_health() -> None:
    app = create_stream_app(Settings())

    def _collect_dep_calls(dependant: Any) -> list[Any]:
        calls = [dep.call for dep in getattr(dependant, "dependencies", [])]
        for child in getattr(dependant, "dependencies", []):
            calls.extend(_collect_dep_calls(child))
        return calls

    found_paths: list[str] = []
    for route in app.routes:
        if hasattr(route, "effective_route_contexts"):
            for ctx in route.effective_route_contexts():
                if ctx.path.startswith("/api/chat"):
                    found_paths.append(ctx.path)
                    calls = _collect_dep_calls(ctx.dependant)
                    if ctx.path != "/api/chat/health":
                        assert require_verified_doctor in calls
        elif isinstance(route, APIRoute) and route.path.startswith("/api/chat"):
            found_paths.append(route.path)
            if route.path != "/api/chat/health":
                assert require_verified_doctor in _collect_dep_calls(route.dependant)

    assert "/api/chat/health" in found_paths
    assert "/api/chat/stream" in found_paths


def test_stream_app_health_is_public(tmp_path: Path) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "h.db"))
    app = create_stream_app(Settings(), repository=repo)
    client = TestClient(app)
    resp = client.get("/api/chat/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_stream_app_reads_x_docpedia_id_token_ignores_auth_and_audits_cited_only(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    settings = Settings(
        AWS_REGION="ap-south-1",
        COGNITO_USER_POOL_ID="ap-south-1_testpool",
        COGNITO_CLIENT_ID="test-client-123",
    )
    issuer = "https://cognito-idp.ap-south-1.amazonaws.com/ap-south-1_testpool"

    def _make_id_jwt(sub: str, groups: list[str]) -> str:
        return jwt.encode(
            {
                "sub": sub,
                "email": f"{sub}@hospital.in",
                "aud": "test-client-123",
                "iss": issuer,
                "token_use": "id",
                "cognito:groups": groups,
                "exp": int((datetime.now(UTC) + timedelta(minutes=15)).timestamp()),
            },
            private_key,
            algorithm="RS256",
        )

    class _FakeSigningKey:
        key = public_key

    class _FakeJwkClient:
        def get_signing_key_from_jwt(self, _tok: str) -> _FakeSigningKey:
            return _FakeSigningKey()

    monkeypatch.setattr("app.auth._get_jwks_client", lambda _url: _FakeJwkClient())

    repo = SqliteDoctorAuthRepository(str(tmp_path / "stream.db"))
    for sub, target_status in (("doc-verified", "VERIFIED"), ("doc-pending", "PENDING")):
        repo.submit_verification(
            sub=sub,
            email=f"{sub}@hospital.in",
            full_name="Dr. Stream",
            nmc_registration_no="KMC-9001",
            state_medical_council="Karnataka Medical Council",
            specialty="Medicine",
        )
        if target_status == "VERIFIED":
            repo.apply_decision(
                target_sub=sub,
                reviewer_sub="admin-1",
                decision="VERIFIED",
                reason="Verified",
            )

    chunks = [
        CitationMetadata(
            chunk_id="c1",
            source_id="s1",
            source_org="openFDA",
            title="Metformin",
            year=2024,
            evidence_tier=1,
            source_url="https://api.fda.gov/metformin",
            parent_section="Dosing",
            text="Metformin 500 mg twice daily.",
            region="USA",
            score=0.9,
        ),
        CitationMetadata(
            chunk_id="c2",
            source_id="s2",
            source_org="ICMR",
            title="ICMR DM",
            year=2024,
            evidence_tier=1,
            source_url="https://icmr.gov.in/dm",
            parent_section="Overview",
            text="Background text.",
            region="India",
            score=0.5,
        ),
    ]
    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(candidate_fetcher=lambda _q, _l: (chunks, "idx-s1")),
        bedrock_client=_MockBedrock(),
        enable_diagnosis_cds=False,
    )
    app = create_stream_app(settings, repository=repo, orchestrator=orch)
    client = TestClient(app)

    valid_verified_jwt = _make_id_jwt("doc-verified", ["VerifiedDoctor"])

    # 1. Valid Authorization: Bearer WITHOUT X-DocPedia-Id-Token must fail with 401
    r_missing = client.post(
        "/api/chat/stream",
        json={"query": "Metformin dose"},
        headers={"Authorization": f"Bearer {valid_verified_jwt}"},
    )
    assert r_missing.status_code == 401

    # 2. PENDING profile -> 403 not_verified
    r_pending = client.post(
        "/api/chat/stream",
        json={"query": "Metformin dose"},
        headers={"X-DocPedia-Id-Token": _make_id_jwt("doc-pending", ["VerifiedDoctor"])},
    )
    assert r_pending.status_code == 403
    assert r_pending.json() == {"error": "not_verified", "status": "PENDING"}

    # 3. VERIFIED profile without VerifiedDoctor group -> 403 group_missing
    r_nogrp = client.post(
        "/api/chat/stream",
        json={"query": "Metformin dose"},
        headers={"X-DocPedia-Id-Token": _make_id_jwt("doc-verified", [])},
    )
    assert r_nogrp.status_code == 403
    assert r_nogrp.json() == {"error": "group_missing"}

    # 4. OAC-style SigV4 Authorization ignored when X-DocPedia-Id-Token is valid -> 200 SSE
    r_ok = client.post(
        "/api/chat/stream",
        json={"query": "Metformin dose"},
        headers={
            "Authorization": "AWS4-HMAC-SHA256 Credential=sigv4-from-cloudfront-oac",
            "X-DocPedia-Id-Token": valid_verified_jwt,
        },
    )
    assert r_ok.status_code == 200
    events = _parse_sse(r_ok.text)
    full_text = "".join(data["text"] for name, data in events if name == "token")
    assert "Use metformin 500 mg [c1]." in full_text
    assert "[Removed: numeric statement without a cited source]" in full_text
    assert "eGFR < 30" not in full_text
    done = [d for n, d in events if n == "done"][0]
    assert done["cited_chunk_ids"] == ["c1"]
    assert done["retrieved_chunk_ids"] == ["c1", "c2"]

    audits = repo.list_clinical_audit_events("doc-verified")
    assert [(a.event_type, a.reason_code, a.route_code) for a in audits] == [
        ("CLINICAL_REQUEST_REFUSED", "group_missing", "chat_stream"),
        ("CLINICAL_QUERY", None, "chat_stream"),
    ]
    assert audits[1].cited_chunk_ids == ["c1"]
    assert "uncited_dose_removed" in audits[1].honesty_flags


def test_stream_app_waking_emits_status_and_error_without_hanging(tmp_path: Path) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "wake.db"))
    repo.submit_verification(
        sub="doc-w1",
        email="doc@h.in",
        full_name="Dr. Wake",
        nmc_registration_no="KMC-9002",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    repo.apply_decision(
        target_sub="doc-w1",
        reviewer_sub="admin-1",
        decision="VERIFIED",
        reason="ok",
    )

    now = [0.0]

    class _WakingOrch(ClinicalOrchestrator):
        def stream_chat(self, request: Any, **_kwargs: Any) -> Any:
            return super().stream_chat(
                request,
                wait_for_waking=True,
                waking_max_wait_s=10.0,
                waking_interval_s=5.0,
                waking_sleep_fn=lambda secs: now.__setitem__(0, now[0] + secs),
                waking_clock_fn=lambda: now[0],
            )

    def _always_resuming(_q: str, _l: int) -> Any:
        raise KnowledgeBaseWaking()

    from app.auth import get_current_doctor
    from app.models import DoctorIdentity

    app = create_stream_app(
        Settings(),
        repository=repo,
        orchestrator=_WakingOrch(
            retriever=HybridRetriever(candidate_fetcher=_always_resuming),
            bedrock_client=_MockBedrock(),
        ),
    )
    app.dependency_overrides[get_current_doctor] = lambda: DoctorIdentity(
        sub="doc-w1", email="doc@h.in", groups=["VerifiedDoctor"]
    )
    client = TestClient(app)

    resp = client.post("/api/chat/stream", json={"query": "Metformin dose"})
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[0] == ("status", {"state": "waking", "elapsed_s": 0})
    assert events[-1] == ("error", {"error": "knowledge_base_waking"})


def test_stream_app_passes_through_degraded_reason_on_done(tmp_path: Path) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "stream_deg.db"))
    repo.submit_verification(
        sub="doc-sd1",
        email="doc@h.in",
        full_name="Dr. S",
        nmc_registration_no="NMC-1",
        state_medical_council="KMC",
        specialty="Medicine",
    )
    repo.apply_decision(
        target_sub="doc-sd1",
        reviewer_sub="admin-1",
        decision="VERIFIED",
        reason="ok",
    )

    from app.auth import get_current_doctor
    from app.models import DoctorIdentity

    def _db_down(_q: str, _l: int) -> Any:
        raise RuntimeError("aurora_error_detail")

    app = create_stream_app(
        Settings(),
        repository=repo,
        orchestrator=ClinicalOrchestrator(
            retriever=HybridRetriever(candidate_fetcher=_db_down),
            bedrock_client=_MockBedrock(),
        ),
    )
    app.dependency_overrides[get_current_doctor] = lambda: DoctorIdentity(
        sub="doc-sd1", email="doc@h.in", groups=["VerifiedDoctor"]
    )
    client = TestClient(app)

    resp = client.post("/api/chat/stream", json={"query": "Metformin dose"})
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    tokens = [d["text"] for name, d in events if name == "token"]
    done = [d for name, d in events if name == "done"][0]
    assert tokens == [RETRIEVAL_UNAVAILABLE_TEXT]
    assert done["fallback_used"] is True
    assert done["degraded_reason"] == "retrieval_unavailable"


def test_stream_app_configures_root_stderr_warning_handler_for_orchestrator(
    monkeypatch: Any,
) -> None:
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level
    buf = io.StringIO()
    try:
        root_logger.handlers.clear()
        root_logger.setLevel(logging.WARNING)
        monkeypatch.setattr(sys, "stderr", buf)

        _configure_root_warning_logging()
        assert len(root_logger.handlers) == 1

        orch_logger = logging.getLogger("orchestrator.pipeline")
        orch_logger.warning("pipeline_degraded stage=answer error_class=RuntimeError")
        orch_logger.info("info_message_should_not_emit")
    finally:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
        for h in orig_handlers:
            root_logger.addHandler(h)
        root_logger.setLevel(orig_level)

    stderr_out = buf.getvalue()
    assert (
        "WARNING orchestrator.pipeline pipeline_degraded stage=answer error_class=RuntimeError"
        in stderr_out
    )
    assert "info_message_should_not_emit" not in stderr_out
