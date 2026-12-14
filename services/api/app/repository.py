"""Storage repositories for doctor verification profiles and auth audit events."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import uuid4

from app.config import Settings
from app.models import (
    AdminDecision,
    AuthAuditEvent,
    ClinicalAuditEvent,
    ClinicalAuditEventType,
    ClinicalAuditReasonCode,
    ClinicalAuditRouteCode,
    DoctorProfile,
    VerificationStatus,
)

logger = logging.getLogger(__name__)

_CLINICAL_AUDIT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "CLINICAL_QUERY",
        "CALCULATOR_EXECUTION",
        "CLINICAL_REQUEST_REFUSED",
        "CLINICAL_STREAM_ABORTED",
    }
)


class AlreadyVerifiedError(RuntimeError):
    """Raised when a VERIFIED doctor attempts to re-submit /me/verification."""


class InvalidTransitionError(RuntimeError):
    """Raised when an admin decision violates the verification state machine."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _format_decision_reason(decision: AdminDecision, reason: str | None) -> str | None:
    cleaned = reason.strip() if reason else ""
    if decision == "REVOKE":
        return f"revoked: {cleaned}"[:300]
    return cleaned[:300] if cleaned else None


def _row_or_item_to_audit(d: dict[str, Any]) -> AuthAuditEvent:
    new_status = d.get("new_status") or d.get("verification_status")
    verif_status = d.get("verification_status")
    if verif_status is None and new_status in {"UNVERIFIED", "PENDING", "VERIFIED", "REJECTED"}:
        verif_status = new_status
    return AuthAuditEvent(
        sub=str(d["sub"]),
        event_sk=str(d["event_sk"]),
        event_type=str(d["event_type"]),
        actor_sub=str(d["actor_sub"]),
        old_status=str(d["old_status"]) if d.get("old_status") is not None else None,
        new_status=str(new_status) if new_status is not None else None,
        verification_status=verif_status,
        result=str(d.get("result") or "success"),
        deleted_count=(
            int(d["deleted_count"]) if d.get("deleted_count") is not None else None
        ),
        state_medical_council=d.get("state_medical_council"),
        reason=d.get("reason"),
        created_at=str(d["created_at"]),
    )


class DoctorAuthRepository(Protocol):
    """Persistence contract for doctor profiles and auth audit logs."""

    def get_profile(
        self, sub: str, *, consistent_read: bool = False
    ) -> DoctorProfile | None: ...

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
        decision: AdminDecision,
        reason: str | None,
    ) -> DoctorProfile | None: ...

    def record_auth_audit(
        self,
        *,
        target_sub: str,
        event_type: str,
        actor_sub: str,
        old_status: str | None,
        new_status: str,
        result: str,
    ) -> AuthAuditEvent: ...

    def list_audit_events(self, sub: str) -> list[AuthAuditEvent]: ...

    def record_clinical_audit(
        self,
        *,
        sub: str,
        event_type: ClinicalAuditEventType,
        index_version: str,
        cited_chunk_ids: Sequence[str],
        honesty_flags: Sequence[str],
        latency_ms: int,
        reason_code: ClinicalAuditReasonCode | None = None,
        route_code: ClinicalAuditRouteCode | None = None,
    ) -> ClinicalAuditEvent: ...

    def list_clinical_audit_events(self, sub: str) -> list[ClinicalAuditEvent]: ...

    def record_history_deleted_audit(
        self,
        *,
        sub: str,
        deleted_count: int,
    ) -> AuthAuditEvent: ...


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
                    old_status TEXT,
                    new_status TEXT,
                    verification_status TEXT,
                    result TEXT NOT NULL DEFAULT 'success',
                    state_medical_council TEXT,
                    reason TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (sub, event_sk)
                )
                """
            )
            for col_def in (
                "old_status TEXT",
                "new_status TEXT",
                "result TEXT NOT NULL DEFAULT 'success'",
                "deleted_count INTEGER",
            ):
                try:
                    self._conn.execute(f"ALTER TABLE auth_audit ADD COLUMN {col_def}")
                except sqlite3.OperationalError:
                    pass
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
                    reason_code TEXT,
                    route_code TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (sub, event_sk)
                )
                """
            )
            for col_def in ("reason_code TEXT", "route_code TEXT"):
                try:
                    self._conn.execute(f"ALTER TABLE clinical_audit ADD COLUMN {col_def}")
                except sqlite3.OperationalError:
                    pass

    def get_profile(
        self, sub: str, *, consistent_read: bool = False
    ) -> DoctorProfile | None:
        _ = consistent_read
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
        now_iso = _iso(_utc_now())
        with self._conn:
            existing = self.get_profile(sub)
            if existing is not None and existing.verification_status == "VERIFIED":
                raise AlreadyVerifiedError("Doctor account is already verified")

            old_status = existing.verification_status if existing else "UNVERIFIED"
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

            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO doctor_profiles (
                        sub, email, full_name, nmc_registration_no,
                        state_medical_council, specialty, verification_status,
                        verified_at, annual_reverify_due, decision_reason,
                        reviewed_by, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            else:
                cur = self._conn.execute(
                    """
                    UPDATE doctor_profiles
                    SET email = ?,
                        full_name = ?,
                        nmc_registration_no = ?,
                        state_medical_council = ?,
                        specialty = ?,
                        verification_status = 'PENDING',
                        verified_at = NULL,
                        annual_reverify_due = NULL,
                        decision_reason = NULL,
                        reviewed_by = NULL,
                        updated_at = ?
                    WHERE sub = ?
                      AND verification_status IN ('UNVERIFIED', 'REJECTED', 'PENDING')
                    """,
                    (
                        profile.email,
                        profile.full_name,
                        profile.nmc_registration_no,
                        profile.state_medical_council,
                        profile.specialty,
                        profile.updated_at,
                        sub,
                    ),
                )
                if cur.rowcount == 0:
                    raise AlreadyVerifiedError("Doctor account is already verified")

            event = AuthAuditEvent(
                sub=sub,
                event_sk=f"{now_iso}#{uuid4().hex[:8]}",
                event_type="VERIFICATION_SUBMITTED",
                actor_sub=sub,
                old_status=old_status,
                new_status="PENDING",
                verification_status="PENDING",
                result="success",
                created_at=now_iso,
            )
            self._insert_audit(event)
        return profile

    def apply_decision(
        self,
        *,
        target_sub: str,
        reviewer_sub: str,
        decision: AdminDecision,
        reason: str | None,
    ) -> DoctorProfile | None:
        with self._conn:
            existing = self.get_profile(target_sub)
            if existing is None:
                return None

            if decision == "VERIFIED" and existing.verification_status == "VERIFIED":
                return existing

            if decision in {"VERIFIED", "REJECTED"}:
                expected_status: VerificationStatus = "PENDING"
            elif decision == "REVOKE":
                expected_status = "VERIFIED"
            else:
                raise InvalidTransitionError(f"Unsupported decision: {decision}")

            if existing.verification_status != expected_status:
                raise InvalidTransitionError(
                    f"Cannot apply {decision} from status {existing.verification_status}"
                )

            now = _utc_now()
            now_iso = _iso(now)
            new_status: VerificationStatus = "VERIFIED" if decision == "VERIFIED" else "REJECTED"
            verified_at = now_iso if decision == "VERIFIED" else None
            annual_due = _iso(now + timedelta(days=365)) if decision == "VERIFIED" else None
            formatted_reason = _format_decision_reason(decision, reason)

            cur = self._conn.execute(
                """
                UPDATE doctor_profiles
                SET verification_status = ?,
                    verified_at = ?,
                    annual_reverify_due = ?,
                    decision_reason = ?,
                    reviewed_by = ?,
                    updated_at = ?
                WHERE sub = ? AND verification_status = ?
                """,
                (
                    new_status,
                    verified_at,
                    annual_due,
                    formatted_reason,
                    reviewer_sub,
                    now_iso,
                    target_sub,
                    expected_status,
                ),
            )
            if cur.rowcount == 0:
                raise InvalidTransitionError("Concurrent verification status change")

            event_type = (
                "VERIFICATION_APPROVED"
                if decision == "VERIFIED"
                else "VERIFICATION_REVOKED"
                if decision == "REVOKE"
                else "VERIFICATION_REJECTED"
            )
            event = AuthAuditEvent(
                sub=target_sub,
                event_sk=f"{now_iso}#{uuid4().hex[:8]}",
                event_type=event_type,
                actor_sub=reviewer_sub,
                old_status=expected_status,
                new_status=new_status,
                verification_status=new_status,
                result="success",
                created_at=now_iso,
            )
            self._insert_audit(event)

            return existing.model_copy(
                update={
                    "verification_status": new_status,
                    "verified_at": verified_at,
                    "annual_reverify_due": annual_due,
                    "decision_reason": formatted_reason,
                    "reviewed_by": reviewer_sub,
                    "updated_at": now_iso,
                }
            )

    def record_auth_audit(
        self,
        *,
        target_sub: str,
        event_type: str,
        actor_sub: str,
        old_status: str | None,
        new_status: str,
        result: str,
    ) -> AuthAuditEvent:
        now_iso = _iso(_utc_now())
        event = AuthAuditEvent(
            sub=target_sub,
            event_sk=f"{now_iso}#{uuid4().hex[:8]}",
            event_type=event_type,
            actor_sub=actor_sub,
            old_status=old_status,
            new_status=new_status,
            result=result,
            created_at=now_iso,
        )
        with self._conn:
            self._insert_audit(event)
        return event

    def list_audit_events(self, sub: str) -> list[AuthAuditEvent]:
        rows = self._conn.execute(
            "SELECT * FROM auth_audit WHERE sub = ? ORDER BY event_sk ASC",
            (sub,),
        ).fetchall()
        return [_row_or_item_to_audit(dict(r)) for r in rows]

    def record_clinical_audit(
        self,
        *,
        sub: str,
        event_type: ClinicalAuditEventType,
        index_version: str,
        cited_chunk_ids: Sequence[str],
        honesty_flags: Sequence[str],
        latency_ms: int,
        reason_code: ClinicalAuditReasonCode | None = None,
        route_code: ClinicalAuditRouteCode | None = None,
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
            reason_code=reason_code,
            route_code=route_code,
            created_at=now_iso,
        )
        with self._conn:
            try:
                self._conn.execute(
                    """
                    INSERT INTO clinical_audit (
                        sub, event_sk, event_type, actor_sub, index_version,
                        cited_chunk_ids_json, honesty_flags_json, latency_ms,
                        reason_code, route_code, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        event.reason_code,
                        event.route_code,
                        event.created_at,
                    ),
                )
            except sqlite3.IntegrityError:
                logger.warning("audit_put_conflict")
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
                    reason_code=d.get("reason_code"),
                    route_code=d.get("route_code"),
                    created_at=d["created_at"],
                )
            )
        return results

    def record_history_deleted_audit(
        self,
        *,
        sub: str,
        deleted_count: int,
    ) -> AuthAuditEvent:
        now_iso = _iso(_utc_now())
        event = AuthAuditEvent(
            sub=sub,
            event_sk=f"{now_iso}#HISTORY_DEL#{uuid4().hex[:8]}",
            event_type="HISTORY_DELETED",
            actor_sub=sub,
            old_status=None,
            new_status=None,
            result=f"deleted_count={int(deleted_count)}",
            deleted_count=int(deleted_count),
            created_at=now_iso,
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO auth_audit (
                    sub, event_sk, event_type, actor_sub,
                    old_status, new_status, result, deleted_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.sub,
                    event.event_sk,
                    event.event_type,
                    event.actor_sub,
                    event.old_status,
                    event.new_status,
                    event.result,
                    event.deleted_count,
                    event.created_at,
                ),
            )
        return event

    def _insert_audit(self, event: AuthAuditEvent) -> None:
        self._conn.execute(
            """
            INSERT INTO auth_audit (
                sub, event_sk, event_type, actor_sub,
                old_status, new_status, result, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.sub,
                event.event_sk,
                event.event_type,
                event.actor_sub,
                event.old_status,
                event.new_status,
                event.result,
                event.created_at,
            ),
        )


def _is_conditional_check_failed(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
        if code == "ConditionalCheckFailedException":
            return True
    return "ConditionalCheckFailedException" in type(exc).__name__ or (
        "ConditionalCheckFailedException" in str(exc)
    )


def dynamodb_boto_config() -> Any:
    """Short bounded DynamoDB retry/timeout config shared across audit and history stores."""
    from botocore.config import Config  # type: ignore[import-not-found, import-untyped]

    return Config(retries={"max_attempts": 2}, connect_timeout=2, read_timeout=3)


class DynamoDoctorAuthRepository:
    """AWS DynamoDB On-Demand repository for chat-dev / stag / prod."""

    def __init__(
        self,
        *,
        profiles_table_name: str,
        audit_table_name: str,
        region_name: str,
        ddb_resource: Any | None = None,
    ) -> None:
        if ddb_resource is None:
            import boto3  # type: ignore[import-not-found, import-untyped]

            ddb_resource = boto3.resource(
                "dynamodb",
                region_name=region_name,
                config=dynamodb_boto_config(),
            )
        self._profiles_table = ddb_resource.Table(profiles_table_name)
        self._audit_table = ddb_resource.Table(audit_table_name)

    def get_profile(
        self, sub: str, *, consistent_read: bool = False
    ) -> DoctorProfile | None:
        resp = self._profiles_table.get_item(
            Key={"sub": sub},
            ConsistentRead=consistent_read,
        )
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
        existing = self.get_profile(sub, consistent_read=True)
        if existing is not None and existing.verification_status == "VERIFIED":
            raise AlreadyVerifiedError("Doctor account is already verified")

        old_status = existing.verification_status if existing else "UNVERIFIED"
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
        try:
            self._profiles_table.put_item(
                Item=profile.model_dump(),
                ConditionExpression=(
                    "attribute_not_exists(#sub) OR #verification_status IN (:u, :r, :p)"
                ),
                ExpressionAttributeNames={
                    "#sub": "sub",
                    "#verification_status": "verification_status",
                },
                ExpressionAttributeValues={
                    ":u": "UNVERIFIED",
                    ":r": "REJECTED",
                    ":p": "PENDING",
                },
            )
        except Exception as exc:
            if _is_conditional_check_failed(exc):
                raise AlreadyVerifiedError("Doctor account is already verified") from exc
            raise

        self._write_audit(
            AuthAuditEvent(
                sub=sub,
                event_sk=f"{now_iso}#{uuid4().hex[:8]}",
                event_type="VERIFICATION_SUBMITTED",
                actor_sub=sub,
                old_status=old_status,
                new_status="PENDING",
                result="success",
                created_at=now_iso,
            )
        )
        return profile

    def apply_decision(
        self,
        *,
        target_sub: str,
        reviewer_sub: str,
        decision: AdminDecision,
        reason: str | None,
    ) -> DoctorProfile | None:
        existing = self.get_profile(target_sub, consistent_read=True)
        if existing is None:
            return None

        if decision == "VERIFIED" and existing.verification_status == "VERIFIED":
            return existing

        if decision in {"VERIFIED", "REJECTED"}:
            expected_status: VerificationStatus = "PENDING"
        elif decision == "REVOKE":
            expected_status = "VERIFIED"
        else:
            raise InvalidTransitionError(f"Unsupported decision: {decision}")

        if existing.verification_status != expected_status:
            raise InvalidTransitionError(
                f"Cannot apply {decision} from status {existing.verification_status}"
            )

        now = _utc_now()
        now_iso = _iso(now)
        new_status: VerificationStatus = "VERIFIED" if decision == "VERIFIED" else "REJECTED"
        verified_at = now_iso if decision == "VERIFIED" else None
        annual_due = _iso(now + timedelta(days=365)) if decision == "VERIFIED" else None
        formatted_reason = _format_decision_reason(decision, reason)

        try:
            self._profiles_table.update_item(
                Key={"sub": target_sub},
                UpdateExpression=(
                    "SET #verification_status = :new_status, "
                    "#verified_at = :verified_at, "
                    "#annual_reverify_due = :annual_due, "
                    "#decision_reason = :reason, "
                    "#reviewed_by = :reviewed_by, "
                    "#updated_at = :updated_at"
                ),
                ConditionExpression="#verification_status = :expected_status",
                ExpressionAttributeNames={
                    "#verification_status": "verification_status",
                    "#verified_at": "verified_at",
                    "#annual_reverify_due": "annual_reverify_due",
                    "#decision_reason": "decision_reason",
                    "#reviewed_by": "reviewed_by",
                    "#updated_at": "updated_at",
                },
                ExpressionAttributeValues={
                    ":new_status": new_status,
                    ":verified_at": verified_at,
                    ":annual_due": annual_due,
                    ":reason": formatted_reason,
                    ":reviewed_by": reviewer_sub,
                    ":updated_at": now_iso,
                    ":expected_status": expected_status,
                },
            )
        except Exception as exc:
            if _is_conditional_check_failed(exc):
                raise InvalidTransitionError("Concurrent verification status change") from exc
            raise

        event_type = (
            "VERIFICATION_APPROVED"
            if decision == "VERIFIED"
            else "VERIFICATION_REVOKED"
            if decision == "REVOKE"
            else "VERIFICATION_REJECTED"
        )
        self._write_audit(
            AuthAuditEvent(
                sub=target_sub,
                event_sk=f"{now_iso}#{uuid4().hex[:8]}",
                event_type=event_type,
                actor_sub=reviewer_sub,
                old_status=expected_status,
                new_status=new_status,
                result="success",
                created_at=now_iso,
            )
        )
        return existing.model_copy(
            update={
                "verification_status": new_status,
                "verified_at": verified_at,
                "annual_reverify_due": annual_due,
                "decision_reason": formatted_reason,
                "reviewed_by": reviewer_sub,
                "updated_at": now_iso,
            }
        )

    def record_auth_audit(
        self,
        *,
        target_sub: str,
        event_type: str,
        actor_sub: str,
        old_status: str | None,
        new_status: str,
        result: str,
    ) -> AuthAuditEvent:
        now_iso = _iso(_utc_now())
        event = AuthAuditEvent(
            sub=target_sub,
            event_sk=f"{now_iso}#{uuid4().hex[:8]}",
            event_type=event_type,
            actor_sub=actor_sub,
            old_status=old_status,
            new_status=new_status,
            result=result,
            created_at=now_iso,
        )
        self._write_audit(event)
        return event

    def list_audit_events(self, sub: str) -> list[AuthAuditEvent]:
        resp = self._audit_table.query(
            KeyConditionExpression="#sub = :s",
            ExpressionAttributeNames={"#sub": "sub"},
            ExpressionAttributeValues={":s": sub},
        )
        return [
            _row_or_item_to_audit(item)
            for item in resp.get("Items", [])
            if item.get("event_type") not in _CLINICAL_AUDIT_EVENT_TYPES
        ]

    def record_clinical_audit(
        self,
        *,
        sub: str,
        event_type: ClinicalAuditEventType,
        index_version: str,
        cited_chunk_ids: Sequence[str],
        honesty_flags: Sequence[str],
        latency_ms: int,
        reason_code: ClinicalAuditReasonCode | None = None,
        route_code: ClinicalAuditRouteCode | None = None,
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
            reason_code=reason_code,
            route_code=route_code,
            created_at=now_iso,
        )
        item = event.model_dump(exclude_none=True)
        self._put_audit_item(item)
        return event

    def list_clinical_audit_events(self, sub: str) -> list[ClinicalAuditEvent]:
        resp = self._audit_table.query(
            KeyConditionExpression="#sub = :s",
            ExpressionAttributeNames={"#sub": "sub"},
            ExpressionAttributeValues={":s": sub},
        )
        return [
            ClinicalAuditEvent(**item)
            for item in resp.get("Items", [])
            if item.get("event_type") in _CLINICAL_AUDIT_EVENT_TYPES
        ]

    def record_history_deleted_audit(
        self,
        *,
        sub: str,
        deleted_count: int,
    ) -> AuthAuditEvent:
        now_iso = _iso(_utc_now())
        event = AuthAuditEvent(
            sub=sub,
            event_sk=f"{now_iso}#HISTORY_DEL#{uuid4().hex[:8]}",
            event_type="HISTORY_DELETED",
            actor_sub=sub,
            old_status=None,
            new_status=None,
            result=f"deleted_count={int(deleted_count)}",
            deleted_count=int(deleted_count),
            created_at=now_iso,
        )
        self._put_audit_item(
            {
                "sub": event.sub,
                "event_sk": event.event_sk,
                "event_type": event.event_type,
                "actor_sub": event.actor_sub,
                "result": event.result,
                "deleted_count": int(deleted_count),
                "created_at": event.created_at,
            }
        )
        return event

    def _put_audit_item(self, item: dict[str, Any]) -> None:
        try:
            self._audit_table.put_item(
                Item=item,
                ConditionExpression=(
                    "attribute_not_exists(#sub) AND attribute_not_exists(#event_sk)"
                ),
                ExpressionAttributeNames={
                    "#sub": "sub",
                    "#event_sk": "event_sk",
                },
            )
        except Exception as exc:
            if _is_conditional_check_failed(exc):
                logger.warning("audit_put_conflict")
                return
            raise

    def _write_audit(self, event: AuthAuditEvent) -> None:
        item = {
            "sub": event.sub,
            "event_sk": event.event_sk,
            "event_type": event.event_type,
            "actor_sub": event.actor_sub,
            "old_status": event.old_status or "NONE",
            "new_status": event.new_status,
            "result": event.result,
            "created_at": event.created_at,
        }
        self._put_audit_item(item)


def build_repository(settings: Settings) -> DoctorAuthRepository:
    """Create the appropriate repository for AWS or local development."""
    if settings.doctor_profiles_table and settings.auth_audit_table:
        return DynamoDoctorAuthRepository(
            profiles_table_name=settings.doctor_profiles_table,
            audit_table_name=settings.auth_audit_table,
            region_name=settings.aws_region,
        )
    return SqliteDoctorAuthRepository(settings.local_auth_db_path)
