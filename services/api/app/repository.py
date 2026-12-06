"""Storage repositories for doctor verification profiles and auth audit events."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol
from uuid import uuid4

from app.config import Settings
from app.models import AuthAuditEvent, ClinicalAuditEvent, DoctorProfile, VerificationStatus


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


class DoctorAuthRepository(Protocol):
    """Persistence contract for doctor profiles and auth audit logs."""

    def get_profile(self, sub: str) -> DoctorProfile | None: ...

    def list_profiles(
        self, status: VerificationStatus | None = None
    ) -> list[DoctorProfile]: ...

    def submit_verification(
        self,
        *,
        sub: str,
        email: str,
        full_name: str,
        nmc_registration_no: str,
        state_medical_council: str,
        specialty: str,
    ) -> DoctorProfile: ...

    def apply_decision(
        self,
        *,
        target_sub: str,
        reviewer_sub: str,
        decision: VerificationStatus,
        reason: str | None,
    ) -> DoctorProfile | None: ...

    def list_audit_events(self, sub: str) -> list[AuthAuditEvent]: ...

    def record_clinical_audit(
        self,
        *,
        sub: str,
        event_type: Literal["CLINICAL_QUERY", "CALCULATOR_EXECUTION"],
        index_version: str,
        cited_chunk_ids: list[str],
        honesty_flags: list[str],
        latency_ms: int,
    ) -> ClinicalAuditEvent: ...

    def list_clinical_audit_events(self, sub: str) -> list[ClinicalAuditEvent]: ...


class SqliteDoctorAuthRepository:
    """Local-dev and unit-test SQLite repository ($0 local fallback)."""

    def __init__(self, db_path: str) -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS doctor_profiles (
                    sub TEXT PRIMARY KEY,
                    email TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    nmc_registration_no TEXT,
                    state_medical_council TEXT,
                    specialty TEXT,
                    verification_status TEXT NOT NULL,
                    verified_at TEXT,
                    annual_reverify_due TEXT,
                    decision_reason TEXT,
                    reviewed_by TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_audit (
                    sub TEXT NOT NULL,
                    event_sk TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_sub TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    state_medical_council TEXT,
                    reason TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (sub, event_sk)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clinical_audit (
                    sub TEXT NOT NULL,
                    event_sk TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_sub TEXT NOT NULL,
                    index_version TEXT NOT NULL,
                    cited_chunk_ids_json TEXT NOT NULL,
                    honesty_flags_json TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (sub, event_sk)
                )
                """
            )

    def get_profile(self, sub: str) -> DoctorProfile | None:
        row = self._conn.execute(
            "SELECT * FROM doctor_profiles WHERE sub = ?", (sub,)
        ).fetchone()
        if row is None:
            return None
        return DoctorProfile(**dict(row))

    def list_profiles(
        self, status: VerificationStatus | None = None
    ) -> list[DoctorProfile]:
        if status is not None:
            rows = self._conn.execute(
                "SELECT * FROM doctor_profiles WHERE verification_status = ? "
                "ORDER BY updated_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM doctor_profiles ORDER BY updated_at DESC"
            ).fetchall()
        return [DoctorProfile(**dict(r)) for r in rows]

    def submit_verification(
        self,
        *,
        sub: str,
        email: str,
        full_name: str,
        nmc_registration_no: str,
        state_medical_council: str,
        specialty: str,
    ) -> DoctorProfile:
        now = _utc_now()
        now_iso = _iso(now)
        profile = DoctorProfile(
            sub=sub,
            email=email,
            full_name=full_name,
            nmc_registration_no=nmc_registration_no,
            state_medical_council=state_medical_council,
            specialty=specialty,
            verification_status="PENDING",
            verified_at=None,
            annual_reverify_due=None,
            decision_reason=None,
            reviewed_by=None,
            updated_at=now_iso,
        )
        event = AuthAuditEvent(
            sub=sub,
            event_sk=f"{now_iso}#{uuid4().hex[:8]}",
            event_type="VERIFICATION_SUBMITTED",
            actor_sub=sub,
            verification_status="PENDING",
            state_medical_council=state_medical_council,
            reason=None,
            created_at=now_iso,
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO doctor_profiles (
                    sub, email, full_name, nmc_registration_no,
                    state_medical_council, specialty, verification_status,
                    verified_at, annual_reverify_due, decision_reason,
                    reviewed_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sub) DO UPDATE SET
                    email = excluded.email,
                    full_name = excluded.full_name,
                    nmc_registration_no = excluded.nmc_registration_no,
                    state_medical_council = excluded.state_medical_council,
                    specialty = excluded.specialty,
                    verification_status = excluded.verification_status,
                    verified_at = NULL,
                    annual_reverify_due = NULL,
                    decision_reason = NULL,
                    reviewed_by = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.sub,
                    profile.email,
                    profile.full_name,
                    profile.nmc_registration_no,
                    profile.state_medical_council,
                    profile.specialty,
                    profile.verification_status,
                    profile.verified_at,
                    profile.annual_reverify_due,
                    profile.decision_reason,
                    profile.reviewed_by,
                    profile.updated_at,
                ),
            )
            self._insert_audit(event)
        return profile

    def apply_decision(
        self,
        *,
        target_sub: str,
        reviewer_sub: str,
        decision: VerificationStatus,
        reason: str | None,
    ) -> DoctorProfile | None:
        existing = self.get_profile(target_sub)
        if existing is None:
            return None

        now = _utc_now()
        now_iso = _iso(now)
        verified_at = now_iso if decision == "VERIFIED" else None
        annual_due = _iso(now + timedelta(days=365)) if decision == "VERIFIED" else None

        updated = existing.model_copy(
            update={
                "verification_status": decision,
                "verified_at": verified_at,
                "annual_reverify_due": annual_due,
                "decision_reason": reason,
                "reviewed_by": reviewer_sub,
                "updated_at": now_iso,
            }
        )
        event = AuthAuditEvent(
            sub=target_sub,
            event_sk=f"{now_iso}#{uuid4().hex[:8]}",
            event_type=(
                "VERIFICATION_APPROVED"
                if decision == "VERIFIED"
                else "VERIFICATION_REJECTED"
            ),
            actor_sub=reviewer_sub,
            verification_status=decision,
            state_medical_council=existing.state_medical_council,
            reason=reason,
            created_at=now_iso,
        )
        with self._conn:
            self._conn.execute(
                """
                UPDATE doctor_profiles
                SET verification_status = ?,
                    verified_at = ?,
                    annual_reverify_due = ?,
                    decision_reason = ?,
                    reviewed_by = ?,
                    updated_at = ?
                WHERE sub = ?
                """,
                (
                    updated.verification_status,
                    updated.verified_at,
                    updated.annual_reverify_due,
                    updated.decision_reason,
                    updated.reviewed_by,
                    updated.updated_at,
                    target_sub,
                ),
            )
            self._insert_audit(event)
        return updated

    def list_audit_events(self, sub: str) -> list[AuthAuditEvent]:
        rows = self._conn.execute(
            "SELECT * FROM auth_audit WHERE sub = ? ORDER BY event_sk ASC",
            (sub,),
        ).fetchall()
        return [AuthAuditEvent(**dict(r)) for r in rows]

    def record_clinical_audit(
        self,
        *,
        sub: str,
        event_type: Literal["CLINICAL_QUERY", "CALCULATOR_EXECUTION"],
        index_version: str,
        cited_chunk_ids: list[str],
        honesty_flags: list[str],
        latency_ms: int,
    ) -> ClinicalAuditEvent:
        now_iso = _iso(_utc_now())
        event = ClinicalAuditEvent(
            sub=sub,
            event_sk=f"{now_iso}#CLINICAL#{uuid4().hex[:8]}",
            event_type=event_type,
            actor_sub=sub,
            index_version=index_version,
            cited_chunk_ids=list(cited_chunk_ids),
            honesty_flags=list(honesty_flags),
            latency_ms=int(latency_ms),
            created_at=now_iso,
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO clinical_audit (
                    sub, event_sk, event_type, actor_sub, index_version,
                    cited_chunk_ids_json, honesty_flags_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.sub,
                    event.event_sk,
                    event.event_type,
                    event.actor_sub,
                    event.index_version,
                    json.dumps(event.cited_chunk_ids),
                    json.dumps(event.honesty_flags),
                    event.latency_ms,
                    event.created_at,
                ),
            )
        return event

    def list_clinical_audit_events(self, sub: str) -> list[ClinicalAuditEvent]:
        rows = self._conn.execute(
            "SELECT * FROM clinical_audit WHERE sub = ? ORDER BY event_sk ASC",
            (sub,),
        ).fetchall()
        results: list[ClinicalAuditEvent] = []
        for row in rows:
            d = dict(row)
            results.append(
                ClinicalAuditEvent(
                    sub=d["sub"],
                    event_sk=d["event_sk"],
                    event_type=d["event_type"],
                    actor_sub=d["actor_sub"],
                    index_version=d["index_version"],
                    cited_chunk_ids=json.loads(d["cited_chunk_ids_json"]),
                    honesty_flags=json.loads(d["honesty_flags_json"]),
                    latency_ms=d["latency_ms"],
                    created_at=d["created_at"],
                )
            )
        return results

    def _insert_audit(self, event: AuthAuditEvent) -> None:
        self._conn.execute(
            """
            INSERT INTO auth_audit (
                sub, event_sk, event_type, actor_sub,
                verification_status, state_medical_council, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.sub,
                event.event_sk,
                event.event_type,
                event.actor_sub,
                event.verification_status,
                event.state_medical_council,
                event.reason,
                event.created_at,
            ),
        )


class DynamoDoctorAuthRepository:
    """AWS DynamoDB On-Demand repository for chat-dev / stag / prod."""

    def __init__(
        self,
        *,
        profiles_table_name: str,
        audit_table_name: str,
        region_name: str,
    ) -> None:
        import boto3  # type: ignore[import-not-found, import-untyped]  # Lambda runtime

        ddb: Any = boto3.resource("dynamodb", region_name=region_name)
        self._profiles_table = ddb.Table(profiles_table_name)
        self._audit_table = ddb.Table(audit_table_name)

    def get_profile(self, sub: str) -> DoctorProfile | None:
        resp = self._profiles_table.get_item(Key={"sub": sub})
        item = resp.get("Item")
        if not item:
            return None
        return DoctorProfile(**item)

    def list_profiles(
        self, status: VerificationStatus | None = None
    ) -> list[DoctorProfile]:
        from boto3.dynamodb.conditions import Attr  # type: ignore[import-not-found, import-untyped]

        scan_kwargs: dict[str, Any] = {}
        if status is not None:
            scan_kwargs["FilterExpression"] = Attr("verification_status").eq(status)

        profiles: list[DoctorProfile] = []
        resp = self._profiles_table.scan(**scan_kwargs)
        profiles.extend(DoctorProfile(**item) for item in resp.get("Items", []))
        while "LastEvaluatedKey" in resp:
            scan_kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
            resp = self._profiles_table.scan(**scan_kwargs)
            profiles.extend(DoctorProfile(**item) for item in resp.get("Items", []))

        profiles.sort(key=lambda p: p.updated_at or "", reverse=True)
        return profiles

    def submit_verification(
        self,
        *,
        sub: str,
        email: str,
        full_name: str,
        nmc_registration_no: str,
        state_medical_council: str,
        specialty: str,
    ) -> DoctorProfile:
        now_iso = _iso(_utc_now())
        profile = DoctorProfile(
            sub=sub,
            email=email,
            full_name=full_name,
            nmc_registration_no=nmc_registration_no,
            state_medical_council=state_medical_council,
            specialty=specialty,
            verification_status="PENDING",
            verified_at=None,
            annual_reverify_due=None,
            decision_reason=None,
            reviewed_by=None,
            updated_at=now_iso,
        )
        self._profiles_table.put_item(Item=profile.model_dump())
        self._write_audit(
            AuthAuditEvent(
                sub=sub,
                event_sk=f"{now_iso}#{uuid4().hex[:8]}",
                event_type="VERIFICATION_SUBMITTED",
                actor_sub=sub,
                verification_status="PENDING",
                state_medical_council=state_medical_council,
                reason=None,
                created_at=now_iso,
            )
        )
        return profile

    def apply_decision(
        self,
        *,
        target_sub: str,
        reviewer_sub: str,
        decision: VerificationStatus,
        reason: str | None,
    ) -> DoctorProfile | None:
        existing = self.get_profile(target_sub)
        if existing is None:
            return None

        now = _utc_now()
        now_iso = _iso(now)
        verified_at = now_iso if decision == "VERIFIED" else None
        annual_due = _iso(now + timedelta(days=365)) if decision == "VERIFIED" else None

        updated = existing.model_copy(
            update={
                "verification_status": decision,
                "verified_at": verified_at,
                "annual_reverify_due": annual_due,
                "decision_reason": reason,
                "reviewed_by": reviewer_sub,
                "updated_at": now_iso,
            }
        )
        self._profiles_table.put_item(Item=updated.model_dump())
        self._write_audit(
            AuthAuditEvent(
                sub=target_sub,
                event_sk=f"{now_iso}#{uuid4().hex[:8]}",
                event_type=(
                    "VERIFICATION_APPROVED"
                    if decision == "VERIFIED"
                    else "VERIFICATION_REJECTED"
                ),
                actor_sub=reviewer_sub,
                verification_status=decision,
                state_medical_council=existing.state_medical_council,
                reason=reason,
                created_at=now_iso,
            )
        )
        return updated

    def list_audit_events(self, sub: str) -> list[AuthAuditEvent]:
        resp = self._audit_table.query(
            KeyConditionExpression="sub = :s",
            ExpressionAttributeValues={":s": sub},
        )
        return [
            AuthAuditEvent(**item)
            for item in resp.get("Items", [])
            if item.get("event_type")
            in {"VERIFICATION_SUBMITTED", "VERIFICATION_APPROVED", "VERIFICATION_REJECTED"}
        ]

    def record_clinical_audit(
        self,
        *,
        sub: str,
        event_type: Literal["CLINICAL_QUERY", "CALCULATOR_EXECUTION"],
        index_version: str,
        cited_chunk_ids: list[str],
        honesty_flags: list[str],
        latency_ms: int,
    ) -> ClinicalAuditEvent:
        now_iso = _iso(_utc_now())
        event = ClinicalAuditEvent(
            sub=sub,
            event_sk=f"{now_iso}#CLINICAL#{uuid4().hex[:8]}",
            event_type=event_type,
            actor_sub=sub,
            index_version=index_version,
            cited_chunk_ids=list(cited_chunk_ids),
            honesty_flags=list(honesty_flags),
            latency_ms=int(latency_ms),
            created_at=now_iso,
        )
        self._audit_table.put_item(Item=event.model_dump())
        return event

    def list_clinical_audit_events(self, sub: str) -> list[ClinicalAuditEvent]:
        resp = self._audit_table.query(
            KeyConditionExpression="sub = :s",
            ExpressionAttributeValues={":s": sub},
        )
        return [
            ClinicalAuditEvent(**item)
            for item in resp.get("Items", [])
            if item.get("event_type") in {"CLINICAL_QUERY", "CALCULATOR_EXECUTION"}
        ]

    def _write_audit(self, event: AuthAuditEvent) -> None:
        self._audit_table.put_item(Item=event.model_dump())


def build_repository(settings: Settings) -> DoctorAuthRepository:
    """Create the appropriate repository for AWS or local development."""
    if settings.doctor_profiles_table and settings.auth_audit_table:
        return DynamoDoctorAuthRepository(
            profiles_table_name=settings.doctor_profiles_table,
            audit_table_name=settings.auth_audit_table,
            region_name=settings.aws_region,
        )
    return SqliteDoctorAuthRepository(settings.local_auth_db_path)
