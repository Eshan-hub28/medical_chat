"""Unit tests for Cognito JWT auth, NMC/SMC verification workflow, and SR-11 gate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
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
    assert "SR-11" in clinical_resp.json()["detail"]


def test_verification_submission_sets_pending_and_blocks_until_reviewer_approves(
    tmp_path: Path,
) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "workflow.db"))
    doctor = DoctorIdentity(sub="doc-202", email="dr.arjun@clinic.in")
    reviewer = DoctorIdentity(
        sub="rev-001",
        email="reviewer@docpedia.in",
        groups=["ClinicalReviewer"],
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

    # Switch back to doctor -> clinical workspace unlocked
    current_user["user"] = doctor
    clinical_resp = client.get("/clinical/status")
    assert clinical_resp.status_code == 200
    assert clinical_resp.json()["access"] == "granted"
    assert clinical_resp.json()["verification_status"] == "VERIFIED"

    # Audit trail recorded submission + approval
    events = repo.list_audit_events("doc-202")
    assert [e.event_type for e in events] == [
        "VERIFICATION_SUBMITTED",
        "VERIFICATION_APPROVED",
    ]


def test_clinical_reviewer_rejection_requires_reason_and_blocks_access(
    tmp_path: Path,
) -> None:
    repo = SqliteDoctorAuthRepository(str(tmp_path / "reject.db"))
    doctor = DoctorIdentity(sub="doc-303", email="dr.karan@clinic.in")
    reviewer = DoctorIdentity(
        sub="rev-002",
        email="reviewer2@docpedia.in",
        groups=["ClinicalReviewer"],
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
        groups=["ClinicalReviewer"],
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
