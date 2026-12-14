"""Unit tests for Cognito JWT auth, NMC/SMC verification workflow, and SR-11 gate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.auth import decode_cognito_jwt, get_current_doctor
from app.config import Settings
from app.main import create_app
from app.models import DoctorIdentity
from app.repository import SqliteDoctorAuthRepository


def _make_test_app(
    tmp_path: Path,
    identity: DoctorIdentity | None = None,
) -> tuple[TestClient, SqliteDoctorAuthRepository]:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "auth_test.db"))
    app = create_app(Settings(), repository=repo)
    if identity is not None:
        app.dependency_overrides[get_current_doctor] = lambda: identity
    return TestClient(app), repo


def test_public_health_requires_no_auth(tmp_path: Path) -> None:
    client, _ = _make_test_app(tmp_path, identity=None)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_protected_routes_return_401_when_unauthenticated(tmp_path: Path) -> None:
    client, _ = _make_test_app(tmp_path, identity=None)

    assert client.get("/me").status_code == 401
    assert (
        client.post(
            "/me/verification",
            json={
                "full_name": "Dr. Asha Rao",
                "nmc_registration_no": "KMC-45678",
                "state_medical_council": "Karnataka Medical Council",
                "specialty": "General Medicine",
            },
        ).status_code
        == 401
    )
    assert client.get("/clinical/status").status_code == 401
    assert (
        client.post(
            "/admin/doctors/doc-1/decision",
            json={"decision": "VERIFIED"},
        ).status_code
        == 401
    )


def test_invalid_bearer_token_returns_401(tmp_path: Path) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "auth_invalid.db"))
    settings = Settings(
        COGNITO_USER_POOL_ID="ap-south-1_testpool",
        COGNITO_CLIENT_ID="test-client-id",
    )
    app = create_app(settings, repository=repo)
    client = TestClient(app)

    resp = client.get("/me", headers={"Authorization": "Bearer not-a-valid-jwt"})
    assert resp.status_code == 401


def test_rs256_jwt_verification_with_jwks_mock(monkeypatch: Any) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    settings = Settings(
        AWS_REGION="ap-south-1",
        COGNITO_USER_POOL_ID="ap-south-1_testpool",
        COGNITO_CLIENT_ID="test-client-123",
    )
    issuer = "https://cognito-idp.ap-south-1.amazonaws.com/ap-south-1_testpool"
    now = datetime.now(UTC)

    token = jwt.encode(
        {
            "sub": "doc-rs256-1",
            "email": "doctor@example.in",
            "aud": "test-client-123",
            "iss": issuer,
            "token_use": "id",
            "cognito:groups": ["ClinicalReviewer"],
            "exp": int((now + timedelta(minutes=15)).timestamp()),
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "kid-1"},
    )

    class _FakeSigningKey:
        key = public_key

    class _FakeJwkClient:
        def get_signing_key_from_jwt(self, _tok: str) -> _FakeSigningKey:
            return _FakeSigningKey()

    monkeypatch.setattr("app.auth._get_jwks_client", lambda _url: _FakeJwkClient())

    claims = decode_cognito_jwt(token, settings)
    assert claims["sub"] == "doc-rs256-1"
    assert claims["email"] == "doctor@example.in"
    assert claims["cognito:groups"] == ["ClinicalReviewer"]


def test_unverified_doctor_gets_default_profile_and_403_on_clinical_gate(
    tmp_path: Path,
) -> None:
    doctor = DoctorIdentity(sub="doc-101", email="dr.meera@hospital.in", full_name="Dr. Meera")
    client, _ = _make_test_app(tmp_path, identity=doctor)

    me_resp = client.get("/me")
    assert me_resp.status_code == 200
    body = me_resp.json()
    assert body["sub"] == "doc-101"
    assert body["profile"]["verification_status"] == "UNVERIFIED"

    clinical_resp = client.get("/clinical/status")
    assert clinical_resp.status_code == 403
    assert clinical_resp.json() == {"error": "not_verified", "status": "UNVERIFIED"}


def test_verification_submission_sets_pending_and_blocks_until_reviewer_approves(
    tmp_path: Path,
) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "workflow.db"))
    doctor = DoctorIdentity(sub="doc-202", email="dr.arjun@clinic.in")
    reviewer = DoctorIdentity(
        sub="rev-001",
        email="reviewer@docpedia.in",
        groups=["PlatformAdmin"],
    )

    app = create_app(Settings(), repository=repo)
    current_user: dict[str, DoctorIdentity] = {"user": doctor}
    app.dependency_overrides[get_current_doctor] = lambda: current_user["user"]
    client = TestClient(app)

    # Invalid NMC format rejected with 422
    bad_resp = client.post(
        "/me/verification",
        json={
            "full_name": "Dr. Arjun Nair",
            "nmc_registration_no": "ABC",
            "state_medical_council": "Kerala State Medical Council",
            "specialty": "Pediatrics",
        },
    )
    assert bad_resp.status_code == 422

    # Valid submission becomes PENDING (never auto-VERIFIED)
    sub_resp = client.post(
        "/me/verification",
        json={
            "full_name": "Dr. Arjun Nair",
            "nmc_registration_no": "kmc/2020/12345",
            "state_medical_council": "Travancore-Cochin Medical Council",
            "specialty": "Pediatrics",
        },
    )
    assert sub_resp.status_code == 200
    sub_data = sub_resp.json()
    assert sub_data["verification_status"] == "PENDING"
    assert sub_data["nmc_registration_no"] == "KMC/2020/12345"

    # PENDING doctor is still blocked from clinical workspace (SR-11)
    assert client.get("/clinical/status").status_code == 403

    # Non-reviewer doctor cannot approve themselves
    self_approve = client.post(
        "/admin/doctors/doc-202/decision",
        json={"decision": "VERIFIED"},
    )
    assert self_approve.status_code == 403

    # Switch to ClinicalReviewer and approve
    current_user["user"] = reviewer
    approve_resp = client.post(
        "/admin/doctors/doc-202/decision",
        json={"decision": "VERIFIED", "reason": "Verified against NMC registry"},
    )
    assert approve_resp.status_code == 200
    approved = approve_resp.json()
    assert approved["verification_status"] == "VERIFIED"
    assert approved["verified_at"] is not None
    assert approved["annual_reverify_due"] is not None
    assert approved["reviewed_by"] == "rev-001"

    verified_dt = datetime.fromisoformat(approved["verified_at"])
    due_dt = datetime.fromisoformat(approved["annual_reverify_due"])
    assert (due_dt - verified_dt).days == 365

    # Without VerifiedDoctor token group yet, /clinical returns 403 group_missing
    current_user["user"] = doctor
    assert client.get("/clinical/status").status_code == 403
    assert client.get("/clinical/status").json() == {"error": "group_missing"}

    # Switch back to doctor with refreshed VerifiedDoctor group -> clinical workspace unlocked
    current_user["user"] = doctor.model_copy(update={"groups": ["VerifiedDoctor"]})
    clinical_resp = client.get("/clinical/status")
    assert clinical_resp.status_code == 200
    assert clinical_resp.json()["access"] == "granted"
    assert clinical_resp.json()["verification_status"] == "VERIFIED"

    # Audit trail recorded submission + approval with non-PII fields only
    events = repo.list_audit_events("doc-202")
    assert [e.event_type for e in events] == [
        "VERIFICATION_SUBMITTED",
        "VERIFICATION_APPROVED",
    ]
    assert events[-1].old_status == "PENDING"
    assert events[-1].new_status == "VERIFIED"
    assert events[-1].result == "success"
    assert events[-1].state_medical_council is None
    assert events[-1].reason is None


def test_clinical_reviewer_rejection_requires_reason_and_blocks_access(
    tmp_path: Path,
) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "reject.db"))
    doctor = DoctorIdentity(sub="doc-303", email="dr.karan@clinic.in")
    reviewer = DoctorIdentity(
        sub="rev-002",
        email="reviewer2@docpedia.in",
        groups=["PlatformAdmin"],
    )

    app = create_app(Settings(), repository=repo)
    current_user: dict[str, DoctorIdentity] = {"user": doctor}
    app.dependency_overrides[get_current_doctor] = lambda: current_user["user"]
    client = TestClient(app)

    client.post(
        "/me/verification",
        json={
            "full_name": "Dr. Karan Shah",
            "nmc_registration_no": "GJ-99881",
            "state_medical_council": "Gujarat Medical Council",
            "specialty": "Cardiology",
        },
    )

    current_user["user"] = reviewer
    missing_reason = client.post(
        "/admin/doctors/doc-303/decision",
        json={"decision": "REJECTED"},
    )
    assert missing_reason.status_code == 422

    reject_resp = client.post(
        "/admin/doctors/doc-303/decision",
        json={"decision": "REJECTED", "reason": "Registration number mismatch"},
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["verification_status"] == "REJECTED"
    assert reject_resp.json()["annual_reverify_due"] is None

    current_user["user"] = doctor
    assert client.get("/clinical/status").status_code == 403


def test_list_doctors_queue_requires_clinical_reviewer_and_filters_status(
    tmp_path: Path,
) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "queue.db"))
    doc_pending = DoctorIdentity(sub="doc-p1", email="pending@hospital.in")
    doc_verified = DoctorIdentity(sub="doc-v1", email="verified@hospital.in")
    reviewer = DoctorIdentity(
        sub="rev-q1",
        email="reviewer@docpedia.in",
        groups=["PlatformAdmin"],
    )

    repo.submit_verification(
        sub=doc_pending.sub,
        email=doc_pending.email,
        full_name="Dr. Pending One",
        nmc_registration_no="KMC-10001",
        state_medical_council="Karnataka Medical Council",
        specialty="Pediatrics",
    )
    repo.submit_verification(
        sub=doc_verified.sub,
        email=doc_verified.email,
        full_name="Dr. Verified Two",
        nmc_registration_no="DMC-20002",
        state_medical_council="Delhi Medical Council",
        specialty="General / Internal Medicine",
    )
    repo.apply_decision(
        target_sub=doc_verified.sub,
        reviewer_sub=reviewer.sub,
        decision="VERIFIED",
        reason="NMC confirmed",
    )

    app = create_app(Settings(), repository=repo)
    current_user: dict[str, DoctorIdentity] = {"user": doc_pending}
    app.dependency_overrides[get_current_doctor] = lambda: current_user["user"]
    client = TestClient(app)

    # Non-reviewer gets HTTP 403
    assert client.get("/admin/doctors").status_code == 403
    assert client.get("/admin/doctors?status=PENDING").status_code == 403

    # Reviewer gets full list and filtered list
    current_user["user"] = reviewer
    all_resp = client.get("/admin/doctors")
    assert all_resp.status_code == 200
    assert {item["sub"] for item in all_resp.json()} == {"doc-p1", "doc-v1"}

    pending_resp = client.get("/admin/doctors?status=PENDING")
    assert pending_resp.status_code == 200
    pending_items = pending_resp.json()
    assert len(pending_items) == 1
    assert pending_items[0]["sub"] == "doc-p1"
    assert pending_items[0]["verification_status"] == "PENDING"


def _make_clinical_matrix_client(
    tmp_path: Path,
    *,
    identity: DoctorIdentity,
    status_in_db: str | None,
    broken_repo: bool = False,
) -> TestClient:
    import sys

    services_root = Path(__file__).resolve().parents[2]
    if str(services_root) not in sys.path:
        sys.path.insert(0, str(services_root))

    from orchestrator.models import CitationMetadata
    from orchestrator.pipeline import ClinicalOrchestrator
    from orchestrator.retriever import HybridRetriever

    class _StubBedrock:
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
            return {
                "output": {
                    "message": {
                        "content": [{"text": "Metformin 500 mg daily [c1]."}]
                    }
                }
            }

    repo = SqliteDoctorAuthRepository(str(tmp_path / f"matrix_{identity.sub}.db"))
    if status_in_db is not None:
        repo.submit_verification(
            sub=identity.sub,
            email=identity.email,
            full_name="Dr. Test Matrix",
            nmc_registration_no="KMC-55551",
            state_medical_council="Karnataka Medical Council",
            specialty="General Medicine",
        )
        if status_in_db == "VERIFIED":
            repo.apply_decision(
                target_sub=identity.sub,
                reviewer_sub="admin-seed",
                decision="VERIFIED",
                reason="Verified",
            )
        elif status_in_db == "REJECTED":
            repo.apply_decision(
                target_sub=identity.sub,
                reviewer_sub="admin-seed",
                decision="REJECTED",
                reason="Invalid document",
            )

    if broken_repo:
        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("DynamoDB ProvisionedThroughputExceededException")

        repo.get_profile = _boom  # type: ignore[method-assign]

    orch = ClinicalOrchestrator(
        retriever=HybridRetriever(
            candidate_fetcher=lambda _q, _lim: (
                [
                    CitationMetadata(
                        chunk_id="c1",
                        source_id="s1",
                        source_org="ICMR",
                        title="ICMR DM",
                        year=2024,
                        evidence_tier=1,
                        source_url="https://icmr.gov.in",
                        parent_section="Management",
                        text="Metformin 500 mg daily.",
                        region="India",
                        score=0.5,
                    )
                ],
                "pgvector-v1",
            )
        ),
        bedrock_client=_StubBedrock(),
        enable_diagnosis_cds=False,
    )
    app = create_app(Settings(), repository=repo, orchestrator=orch)
    app.dependency_overrides[get_current_doctor] = lambda: identity
    return TestClient(app)


def test_all_clinical_and_admin_routes_enforce_router_dependencies() -> None:
    from fastapi.routing import APIRoute

    from app.auth import get_current_doctor, require_platform_admin, require_verified_doctor

    app = create_app(Settings())
    clinical_paths: list[str] = []
    admin_paths: list[str] = []
    history_read_paths: list[str] = []
    history_delete_paths: list[str] = []

    def _collect_dep_calls(dependant: Any) -> list[Any]:
        calls = [dep.call for dep in getattr(dependant, "dependencies", [])]
        for child in getattr(dependant, "dependencies", []):
            calls.extend(_collect_dep_calls(child))
        return calls

    def _iter_effective_routes(routes: list[Any]) -> list[tuple[str, set[str], Any]]:
        found: list[tuple[str, set[str], Any]] = []
        for route in routes:
            if hasattr(route, "effective_route_contexts"):
                for ctx in route.effective_route_contexts():
                    ctx_methods = getattr(ctx, "methods", None) or set()
                    found.append((ctx.path, ctx_methods, ctx.dependant))
            elif isinstance(route, APIRoute):
                found.append((route.path, route.methods or set(), route.dependant))
        return found

    for path, methods, dependant in _iter_effective_routes(app.routes):
        calls = _collect_dep_calls(dependant)
        if path.startswith("/clinical"):
            clinical_paths.append(path)
            assert require_verified_doctor in calls, (
                f"{path} missing require_verified_doctor router dependency"
            )
        elif path.startswith("/admin"):
            admin_paths.append(path)
            assert require_platform_admin in calls, (
                f"{path} missing require_platform_admin router dependency"
            )
        elif path.startswith("/history"):
            if "GET" in methods:
                history_read_paths.append(path)
                assert require_verified_doctor in calls, (
                    f"GET {path} missing require_verified_doctor dependency"
                )
            if "DELETE" in methods:
                history_delete_paths.append(path)
                assert get_current_doctor in calls, (
                    f"DELETE {path} missing get_current_doctor dependency"
                )

    assert "/clinical/status" in clinical_paths
    assert "/clinical/chat" in clinical_paths
    assert "/clinical/calculators" in clinical_paths
    assert "/clinical/calculators/{calculator_id}" in clinical_paths
    assert "/admin/doctors" in admin_paths
    assert "/admin/doctors/{target_sub}/decision" in admin_paths
    assert "/history" in history_read_paths
    assert "/history/{conv_id}" in history_read_paths
    assert "/history" in history_delete_paths
    assert "/history/{conv_id}" in history_delete_paths


def test_cognito_groups_parser_variants_id_token_only_and_headers_ignored(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from app.auth import claims_to_identity, parse_cognito_groups

    assert parse_cognito_groups("[VerifiedDoctor PlatformAdmin]") == [
        "VerifiedDoctor",
        "PlatformAdmin",
    ]
    assert parse_cognito_groups(["VerifiedDoctor", "ClinicalReviewer"]) == [
        "VerifiedDoctor",
        "ClinicalReviewer",
    ]
    assert parse_cognito_groups('["VerifiedDoctor", "PlatformAdmin"]') == [
        "VerifiedDoctor",
        "PlatformAdmin",
    ]
    assert parse_cognito_groups(None) == []
    assert parse_cognito_groups("") == []
    assert parse_cognito_groups("[]") == []

    ident = claims_to_identity(
        {"sub": "s1", "email": "d@h.in", "cognito:groups": "[VerifiedDoctor PlatformAdmin]"}
    )
    assert ident.groups == ["VerifiedDoctor", "PlatformAdmin"]

    # Access token (token_use='access') must be rejected even if cryptographically valid
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    settings = Settings(
        AWS_REGION="ap-south-1",
        COGNITO_USER_POOL_ID="ap-south-1_testpool",
        COGNITO_CLIENT_ID="test-client-123",
    )
    issuer = "https://cognito-idp.ap-south-1.amazonaws.com/ap-south-1_testpool"
    access_token = jwt.encode(
        {
            "sub": "s1",
            "aud": "test-client-123",
            "iss": issuer,
            "token_use": "access",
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
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        decode_cognito_jwt(access_token, settings)
    assert exc_info.value.status_code == 401

    # Client-controlled headers claiming groups are ignored; ENVIRONMENT=local has NO auth bypass
    repo = SqliteDoctorAuthRepository(str(tmp_path / "no_bypass.db"))
    app_local = create_app(Settings(ENVIRONMENT="local"), repository=repo)
    client_local = TestClient(app_local)
    assert (
        client_local.get(
            "/me",
            headers={
                "X-Cognito-Groups": "VerifiedDoctor PlatformAdmin",
                "X-User-Sub": "doc-1",
            },
        ).status_code
        == 401
    )

    # Even when dependency_overrides authenticates doctor without VerifiedDoctor, header is ignored
    app_local.dependency_overrides[get_current_doctor] = lambda: DoctorIdentity(
        sub="doc-hdr", email="doc@h.in", groups=[]
    )
    repo.submit_verification(
        sub="doc-hdr",
        email="doc@h.in",
        full_name="Dr. Header Test",
        nmc_registration_no="KMC-88811",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    repo.apply_decision(
        target_sub="doc-hdr",
        reviewer_sub="admin-1",
        decision="VERIFIED",
        reason="ok",
    )
    resp = client_local.get(
        "/clinical/status",
        headers={"X-Cognito-Groups": "VerifiedDoctor", "cognito-groups": "VerifiedDoctor"},
    )
    assert resp.status_code == 403
    assert resp.json() == {"error": "group_missing"}


def test_clinical_matrix_no_group_pending_403_not_verified(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m1", email="m1@h.in", groups=[]),
        status_in_db="PENDING",
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 403
    assert resp.json() == {"error": "not_verified", "status": "PENDING"}


def test_clinical_matrix_no_group_verified_403_group_missing(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m2", email="m2@h.in", groups=[]),
        status_in_db="VERIFIED",
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 403
    assert resp.json() == {"error": "group_missing"}


def test_clinical_matrix_verified_doctor_pending_403_not_verified(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m3", email="m3@h.in", groups=["VerifiedDoctor"]),
        status_in_db="PENDING",
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 403
    assert resp.json() == {"error": "not_verified", "status": "PENDING"}


def test_clinical_matrix_verified_doctor_rejected_403_not_verified(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m4", email="m4@h.in", groups=["VerifiedDoctor"]),
        status_in_db="REJECTED",
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 403
    assert resp.json() == {"error": "not_verified", "status": "REJECTED"}


def test_clinical_matrix_verified_doctor_no_profile_403_not_verified(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m5", email="m5@h.in", groups=["VerifiedDoctor"]),
        status_in_db=None,
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 403
    assert resp.json() == {"error": "not_verified", "status": "UNVERIFIED"}


def test_clinical_matrix_verified_doctor_verified_200(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m6", email="m6@h.in", groups=["VerifiedDoctor"]),
        status_in_db="VERIFIED",
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 200


def test_clinical_matrix_platform_admin_only_verified_403_group_missing(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m7", email="m7@h.in", groups=["PlatformAdmin"]),
        status_in_db="VERIFIED",
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 403
    assert resp.json() == {"error": "group_missing"}


def test_clinical_matrix_dynamodb_error_503_profile_unavailable(tmp_path: Path) -> None:
    client = _make_clinical_matrix_client(
        tmp_path,
        identity=DoctorIdentity(sub="m8", email="m8@h.in", groups=["VerifiedDoctor"]),
        status_in_db="VERIFIED",
        broken_repo=True,
    )
    resp = client.post("/clinical/chat", json={"query": "Metformin dose?", "stream": False})
    assert resp.status_code == 503
    assert resp.json() == {"error": "profile_unavailable"}


def test_admin_matrix_clinical_reviewer_only_403(tmp_path: Path) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "admin_cr.db"))
    repo.submit_verification(
        sub="target-1",
        email="target@h.in",
        full_name="Dr. Target",
        nmc_registration_no="KMC-1001",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    app = create_app(Settings(), repository=repo)
    app.dependency_overrides[get_current_doctor] = lambda: DoctorIdentity(
        sub="cr-1", email="cr@docpedia.in", groups=["ClinicalReviewer"]
    )
    client = TestClient(app)

    r_list = client.get("/admin/doctors")
    assert r_list.status_code == 403
    assert r_list.json() == {"error": "admin_group_required"}

    r_dec = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "VERIFIED", "reason": "ok"},
    )
    assert r_dec.status_code == 403
    assert r_dec.json() == {"error": "admin_group_required"}


def test_admin_matrix_verified_doctor_only_403(tmp_path: Path) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "admin_vd.db"))
    repo.submit_verification(
        sub="target-1",
        email="target@h.in",
        full_name="Dr. Target",
        nmc_registration_no="KMC-1001",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    app = create_app(Settings(), repository=repo)
    app.dependency_overrides[get_current_doctor] = lambda: DoctorIdentity(
        sub="vd-1", email="vd@h.in", groups=["VerifiedDoctor"]
    )
    client = TestClient(app)

    assert client.get("/admin/doctors").status_code == 403
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "VERIFIED", "reason": "ok"},
        ).status_code
        == 403
    )


def _seed_admin_lifecycle(tmp_path: Path):
    from app.auth import CognitoGroupSync

    class _FakeCognitoClient:
        def __init__(self) -> None:
            self.adds: list[tuple[str, str, str]] = []
            self.removes: list[tuple[str, str, str]] = []
            self.sign_outs: list[tuple[str, str]] = []
            self.fail_add = False

        def admin_add_user_to_group(
            self, *, UserPoolId: str, Username: str, GroupName: str
        ) -> None:
            if self.fail_add:
                err = RuntimeError("UserNotFoundException")
                err.response = {"Error": {"Code": "UserNotFoundException"}}  # type: ignore[attr-defined]
                raise err
            self.adds.append((UserPoolId, Username, GroupName))

        def admin_remove_user_from_group(
            self, *, UserPoolId: str, Username: str, GroupName: str
        ) -> None:
            self.removes.append((UserPoolId, Username, GroupName))

        def admin_user_global_sign_out(self, *, UserPoolId: str, Username: str) -> None:
            self.sign_outs.append((UserPoolId, Username))

    fake_cog = _FakeCognitoClient()
    repo = SqliteDoctorAuthRepository(str(tmp_path / "admin_pa.db"))
    repo.submit_verification(
        sub="target-1",
        email="target@h.in",
        full_name="Dr. Target",
        nmc_registration_no="KMC-1001",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    repo.submit_verification(
        sub="admin-1",
        email="admin@docpedia.in",
        full_name="Dr. Admin",
        nmc_registration_no="KMC-9001",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )

    group_sync = CognitoGroupSync(
        user_pool_id="ap-south-1_pool",
        region_name="ap-south-1",
        cognito_client=fake_cog,
    )
    app = create_app(Settings(), repository=repo, group_sync=group_sync)
    admin_identity = DoctorIdentity(
        sub="admin-1", email="admin@docpedia.in", groups=["PlatformAdmin"]
    )
    current = {"user": admin_identity}
    app.dependency_overrides[get_current_doctor] = lambda: current["user"]
    return TestClient(app), repo, fake_cog, current, admin_identity


def test_admin_self_decision_forbidden_403(tmp_path: Path) -> None:
    client, _, _, _, _ = _seed_admin_lifecycle(tmp_path)
    r_self = client.post(
        "/admin/doctors/admin-1/decision",
        json={"decision": "VERIFIED", "reason": "self"},
    )
    assert r_self.status_code == 403
    assert r_self.json() == {"error": "self_decision_forbidden"}


def test_admin_cannot_revoke_pending_doctor_409(tmp_path: Path) -> None:
    client, _, _, _, _ = _seed_admin_lifecycle(tmp_path)
    r_bad_rev = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "REVOKE", "reason": "premature"},
    )
    assert r_bad_rev.status_code == 409
    assert r_bad_rev.json() == {"error": "invalid_transition"}


def test_admin_list_doctors_returns_200(tmp_path: Path) -> None:
    client, _, _, _, _ = _seed_admin_lifecycle(tmp_path)
    assert client.get("/admin/doctors").status_code == 200


def test_admin_approve_group_sync_failure_keeps_verified_and_audits_500(tmp_path: Path) -> None:
    client, repo, fake_cog, _, _ = _seed_admin_lifecycle(tmp_path)
    fake_cog.fail_add = True
    r_fail_sync = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "VERIFIED", "reason": "NMC checked"},
    )
    assert r_fail_sync.status_code == 500
    assert r_fail_sync.json() == {"error": "group_sync_failed"}
    prof = repo.get_profile("target-1")
    assert prof is not None and prof.verification_status == "VERIFIED"
    audits = repo.list_audit_events("target-1")
    assert audits[-1].result == "group_sync_failed"
    assert audits[-1].state_medical_council is None
    assert audits[-1].reason is None


def test_admin_approve_idempotent_repairs_verified_doctor_group(tmp_path: Path) -> None:
    client, _, fake_cog, _, _ = _seed_admin_lifecycle(tmp_path)
    fake_cog.fail_add = True
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "VERIFIED", "reason": "NMC checked"},
        ).status_code
        == 500
    )
    fake_cog.fail_add = False
    r_repair = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "VERIFIED", "reason": "repair"},
    )
    assert r_repair.status_code == 200
    assert r_repair.json()["verification_status"] == "VERIFIED"
    assert ("ap-south-1_pool", "target-1", "VerifiedDoctor") in fake_cog.adds


def test_verified_doctor_cannot_resubmit_verification_409(tmp_path: Path) -> None:
    client, _, _, current, _ = _seed_admin_lifecycle(tmp_path)
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "VERIFIED", "reason": "ok"},
        ).status_code
        == 200
    )
    current["user"] = DoctorIdentity(sub="target-1", email="target@h.in", groups=["VerifiedDoctor"])
    r_resubmit = client.post(
        "/me/verification",
        json={
            "full_name": "Dr. Target Edited",
            "nmc_registration_no": "KMC-9999",
            "state_medical_council": "Karnataka Medical Council",
            "specialty": "Medicine",
        },
    )
    assert r_resubmit.status_code == 409
    assert r_resubmit.json() == {"error": "already_verified"}


def test_admin_revoke_sets_rejected_reason_removes_group_and_signs_out(tmp_path: Path) -> None:
    client, _, fake_cog, _, _ = _seed_admin_lifecycle(tmp_path)
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "VERIFIED", "reason": "ok"},
        ).status_code
        == 200
    )
    r_revoke = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "REVOKE", "reason": "nmc_suspended"},
    )
    assert r_revoke.status_code == 200
    rev_body = r_revoke.json()
    assert rev_body["verification_status"] == "REJECTED"
    assert rev_body["decision_reason"] == "revoked: nmc_suspended"
    assert ("ap-south-1_pool", "target-1", "VerifiedDoctor") in fake_cog.removes
    assert ("ap-south-1_pool", "target-1") in fake_cog.sign_outs


def test_admin_cannot_approve_already_rejected_doctor_409(tmp_path: Path) -> None:
    client, _, _, _, _ = _seed_admin_lifecycle(tmp_path)
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "REJECTED", "reason": "bad doc"},
        ).status_code
        == 200
    )
    r_bad_approve = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "VERIFIED", "reason": "retry"},
    )
    assert r_bad_approve.status_code == 409
    assert r_bad_approve.json() == {"error": "invalid_transition"}


def test_revoked_doctor_can_resubmit_and_edit_pending_verification(tmp_path: Path) -> None:
    client, _, _, current, _ = _seed_admin_lifecycle(tmp_path)
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "VERIFIED", "reason": "ok"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/admin/doctors/target-1/decision",
            json={"decision": "REVOKE", "reason": "nmc_suspended"},
        ).status_code
        == 200
    )
    current["user"] = DoctorIdentity(sub="target-1", email="target@h.in", groups=[])
    r_reapply = client.post(
        "/me/verification",
        json={
            "full_name": "Dr. Target Reapply",
            "nmc_registration_no": "KMC-1002",
            "state_medical_council": "Karnataka Medical Council",
            "specialty": "Medicine",
        },
    )
    assert r_reapply.status_code == 200
    assert r_reapply.json()["verification_status"] == "PENDING"
    r_edit_pending = client.post(
        "/me/verification",
        json={
            "full_name": "Dr. Target Reapply 2",
            "nmc_registration_no": "KMC-1003",
            "state_medical_council": "Karnataka Medical Council",
            "specialty": "Cardiology",
        },
    )
    assert r_edit_pending.status_code == 200
    assert r_edit_pending.json()["verification_status"] == "PENDING"
    assert r_edit_pending.json()["nmc_registration_no"] == "KMC-1003"


def test_b5_get_me_redacts_decision_reason_and_reviewed_by_while_admin_keeps_them(
    tmp_path: Path,
) -> None:
    client, _, _, current, admin_identity = _seed_admin_lifecycle(tmp_path)
    dec_resp = client.post(
        "/admin/doctors/target-1/decision",
        json={"decision": "REJECTED", "reason": "Internal QA note: mismatch on seal"},
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["decision_reason"] == "Internal QA note: mismatch on seal"
    assert dec_resp.json()["reviewed_by"] == "admin-1"

    admin_list = client.get("/admin/doctors").json()
    target_row = next(item for item in admin_list if item["sub"] == "target-1")
    assert target_row["decision_reason"] == "Internal QA note: mismatch on seal"
    assert target_row["reviewed_by"] == "admin-1"

    current["user"] = DoctorIdentity(sub="target-1", email="target@h.in", groups=[])
    me_body = client.get("/me").json()
    assert me_body["profile"]["verification_status"] == "REJECTED"
    assert me_body["profile"]["decision_reason"] is None
    assert me_body["profile"]["reviewed_by"] is None
    assert "Internal QA note" not in str(me_body)
    _ = admin_identity


def test_dynamo_repository_conditional_writes_consistent_read_and_legacy_audit_read() -> None:
    from app.repository import DynamoDoctorAuthRepository, InvalidTransitionError

    class _FakeTable:
        def __init__(self, name: str) -> None:
            self.name = name
            self.items: dict[str, dict[str, Any]] = {}
            self.audit_items: list[dict[str, Any]] = []
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def get_item(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(("get_item", kwargs))
            sub = kwargs["Key"]["sub"]
            return {"Item": self.items[sub]} if sub in self.items else {}

        def put_item(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(("put_item", kwargs))
            if self.name == "profiles":
                assert "ConditionExpression" in kwargs
                item = dict(kwargs["Item"])
                self.items[item["sub"]] = item
            else:
                self.audit_items.append(dict(kwargs["Item"]))
            return {}

        def update_item(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(("update_item", kwargs))
            assert kwargs["ConditionExpression"] == "#verification_status = :expected_status"
            sub = kwargs["Key"]["sub"]
            vals = kwargs["ExpressionAttributeValues"]
            cur = self.items.get(sub)
            if not cur or cur.get("verification_status") != vals[":expected_status"]:
                err = RuntimeError("ConditionalCheckFailedException")
                err.response = {"Error": {"Code": "ConditionalCheckFailedException"}}  # type: ignore[attr-defined]
                raise err
            cur["verification_status"] = vals[":new_status"]
            cur["verified_at"] = vals[":verified_at"]
            cur["annual_reverify_due"] = vals[":annual_due"]
            cur["decision_reason"] = vals[":reason"]
            cur["reviewed_by"] = vals[":reviewed_by"]
            cur["updated_at"] = vals[":updated_at"]
            return {}

        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": list(self.audit_items)}

    class _FakeDdb:
        def __init__(self) -> None:
            self.profiles = _FakeTable("profiles")
            self.audit = _FakeTable("audit")

        def Table(self, name: str) -> _FakeTable:
            return self.profiles if "profile" in name else self.audit

    ddb = _FakeDdb()
    repo = DynamoDoctorAuthRepository(
        profiles_table_name="profiles",
        audit_table_name="audit",
        region_name="ap-south-1",
        ddb_resource=ddb,
    )
    repo.submit_verification(
        sub="dyn-1",
        email="dyn@h.in",
        full_name="Dr. Dynamo",
        nmc_registration_no="KMC-4321",
        state_medical_council="Karnataka Medical Council",
        specialty="Medicine",
    )
    repo.apply_decision(
        target_sub="dyn-1",
        reviewer_sub="admin-1",
        decision="VERIFIED",
        reason="NMC matched",
    )
    # get_profile must pass ConsistentRead=True when requested
    prof = repo.get_profile("dyn-1", consistent_read=True)
    assert prof is not None and prof.verification_status == "VERIFIED"
    assert any(
        c[0] == "get_item" and c[1].get("ConsistentRead") is True
        for c in ddb.profiles.calls
    )
    # apply_decision used update_item (no unconditional put_item)
    assert sum(1 for c in ddb.profiles.calls if c[0] == "put_item") == 1
    assert sum(1 for c in ddb.profiles.calls if c[0] == "update_item") == 1

    # Audit items contain NO state_medical_council, reason, name, email, or reg_no
    for audit_item in ddb.audit.audit_items:
        assert set(audit_item.keys()) == {
            "sub",
            "event_sk",
            "event_type",
            "actor_sub",
            "old_status",
            "new_status",
            "result",
            "created_at",
        }

    # Inject a legacy audit row and verify list_audit_events reads BOTH old and new shapes
    ddb.audit.audit_items.insert(
        0,
        {
            "sub": "dyn-1",
            "event_sk": "2026-12-01T00:00:00+00:00#legacy1",
            "event_type": "VERIFICATION_SUBMITTED",
            "actor_sub": "dyn-1",
            "verification_status": "PENDING",
            "state_medical_council": "Karnataka Medical Council",
            "reason": None,
            "created_at": "2026-12-01T00:00:00+00:00",
        },
    )
    events = repo.list_audit_events("dyn-1")
    assert len(events) == 3
    assert events[0].verification_status == "PENDING"
    assert events[1].new_status == "PENDING"
    assert events[2].new_status == "VERIFIED"

    # Rejecting already VERIFIED profile fails ConditionExpression -> InvalidTransitionError
    with pytest.raises(InvalidTransitionError):
        repo.apply_decision(
            target_sub="dyn-1",
            reviewer_sub="admin-1",
            decision="REJECTED",
            reason="too late",
        )
