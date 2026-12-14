"""Cognito JWT verification, Cognito group sync, and SR-11 / PlatformAdmin dependencies."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import anyio
import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from jwt import InvalidTokenError, PyJWKClient

from app.config import Settings, get_settings
from app.models import (
    ClinicalAuditEventType,
    ClinicalAuditReasonCode,
    ClinicalAuditRouteCode,
    DoctorIdentity,
    DoctorProfile,
)
from app.repository import DoctorAuthRepository

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import ChatTurn, OrchestratorRequest, PatientContext  # noqa: E402

_ALLOWED_VALIDATION_LOC_NAMES: frozenset[str] = frozenset(
    {
        "body",
        "query",
        "path",
        "header",
        *OrchestratorRequest.model_fields.keys(),
        *PatientContext.model_fields.keys(),
        *ChatTurn.model_fields.keys(),
    }
)


def sanitize_validation_errors(
    errors: Sequence[Mapping[str, Any]],
    allowed_loc_names: frozenset[str] = _ALLOWED_VALIDATION_LOC_NAMES,
) -> list[dict[str, Any]]:
    """Keep only int (not bool), 'body'/allowed field names (else '<extra>'), and type."""
    safe_errors: list[dict[str, Any]] = []
    for err in errors:
        safe_loc = [
            item
            if (isinstance(item, int) and not isinstance(item, bool))
            or (isinstance(item, str) and item in allowed_loc_names)
            else "<extra>"
            for item in err.get("loc", ())
        ]
        safe_errors.append(
            {
                "loc": safe_loc,
                "type": str(err.get("type", "validation_error")),
            }
        )
    return safe_errors


class ApiJsonError(Exception):
    """HTTP error carrying an exact top-level JSON payload (no `detail` wrapper)."""

    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        super().__init__(str(payload))
        self.status_code = status_code
        self.payload = payload


logger = logging.getLogger(__name__)


def clinical_route_code(path: str) -> ClinicalAuditRouteCode | None:
    """Map protected clinical paths to fixed non-PII audit route codes."""
    if path == "/clinical/status":
        return "clinical_status"
    if path == "/clinical/chat":
        return "clinical_chat"
    if path == "/clinical/calculators":
        return "clinical_calculators"
    if path.startswith("/clinical/calculators/"):
        return "clinical_calculator_exec"
    if path == "/api/chat/stream":
        return "chat_stream"
    return None


def safe_record_clinical_audit(
    repo: DoctorAuthRepository | None,
    *,
    sub: str,
    event_type: ClinicalAuditEventType,
    index_version: str = "",
    cited_chunk_ids: Sequence[str] | None = None,
    honesty_flags: Sequence[str] | None = None,
    latency_ms: int = 0,
    reason_code: ClinicalAuditReasonCode | None = None,
    route_code: ClinicalAuditRouteCode | None = None,
) -> None:
    """Write clinical audit entry; log error code only on failure without changing response."""
    if repo is None:
        return
    try:
        repo.record_clinical_audit(
            sub=sub,
            event_type=event_type,
            index_version=index_version,
            cited_chunk_ids=cited_chunk_ids or [],
            honesty_flags=honesty_flags or [],
            latency_ms=latency_ms,
            reason_code=reason_code,
            route_code=route_code,
        )
    except Exception as exc:
        logger.warning("clinical_audit_write_failed error=%s", type(exc).__name__)


@dataclass
class StreamAuditState:
    """Shared outcome state across sync SSE generator, async wrapper, and ASGI response."""

    audited: bool = False
    abort_reason: ClinicalAuditReasonCode = "client_disconnect"


_STREAM_EOF = object()


class _AuditedStreamingResponse(StreamingResponse):
    """StreamingResponse ensuring unstarted/cancelled streams still close and audit once."""

    def __init__(
        self,
        content: AsyncIterator[str],
        *,
        on_close_sync: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(content, **kwargs)
        self._on_close_sync = on_close_sync

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self._on_close_sync)


def build_audited_sse_response(
    *,
    gen: Iterator[str],
    state: StreamAuditState,
    repo: DoctorAuthRepository | None,
    sub: str,
    started_ms: float,
    route_code: ClinicalAuditRouteCode,
) -> StreamingResponse:
    """Wrap sync SSE generator in an async wrapper that guarantees exactly one audit row."""
    audit_lock = threading.Lock()

    def _close_and_audit_once() -> None:
        try:
            close_fn = getattr(gen, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.warning(
                        "stream_close_failed error=%s",
                        type(exc).__name__,
                    )
        finally:
            reason_to_audit: ClinicalAuditReasonCode | None = None
            with audit_lock:
                if not state.audited:
                    state.audited = True
                    reason_to_audit = state.abort_reason
            if reason_to_audit is not None:
                safe_record_clinical_audit(
                    repo,
                    sub=sub,
                    event_type="CLINICAL_STREAM_ABORTED",
                    latency_ms=int((time.perf_counter() - started_ms) * 1000),
                    reason_code=reason_to_audit,
                    route_code=route_code,
                )

    def _next_item() -> Any:
        return next(gen, _STREAM_EOF)

    async def _async_stream() -> AsyncIterator[str]:
        try:
            while True:
                item = await anyio.to_thread.run_sync(_next_item)
                if item is _STREAM_EOF:
                    break
                yield item
        except anyio.get_cancelled_exc_class():
            raise
        except Exception:
            if state.abort_reason == "client_disconnect":
                state.abort_reason = "model_error"
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(_close_and_audit_once)

    return _AuditedStreamingResponse(
        _async_stream(),
        on_close_sync=_close_and_audit_once,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _resolve_signed_in_sub(request: Request) -> str | None:
    """Return verified caller sub if request carries valid auth or test override, else None."""
    override = request.app.dependency_overrides.get(get_current_doctor)
    if callable(override):
        try:
            identity = override()
            return str(identity.sub) if getattr(identity, "sub", None) else None
        except Exception:
            return None
    try:
        cfg_provider = request.app.dependency_overrides.get(get_settings, get_settings)
        cfg = cfg_provider()
        header_name = getattr(request.app.state, "auth_token_header", "Authorization")
        token = _extract_id_token(request, header_name)
        claims = decode_cognito_jwt(token, cfg)
        identity = claims_to_identity(claims)
        return identity.sub
    except Exception:
        return None


def install_safe_validation_handler(application: FastAPI) -> None:
    """Return 422 with safe field locations/types only (no input, ctx, or extra keys)."""

    @application.exception_handler(RequestValidationError)
    def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        route_code = clinical_route_code(request.url.path)
        if route_code is not None and not getattr(
            request.state, "clinical_audit_recorded", False
        ):
            sub = _resolve_signed_in_sub(request)
            if sub:
                repo = getattr(request.app.state, "auth_repository", None)
                safe_record_clinical_audit(
                    repo,
                    sub=sub,
                    event_type="CLINICAL_REQUEST_REFUSED",
                    reason_code="validation",
                    route_code=route_code,
                )
                request.state.clinical_audit_recorded = True
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": sanitize_validation_errors(exc.errors())},
        )


@lru_cache(maxsize=8)
def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)


def parse_cognito_groups(raw_groups: Any) -> list[str]:
    """Parse `cognito:groups` from list, JSON array string, `[A B]` string, or empty."""
    if not raw_groups:
        return []
    if isinstance(raw_groups, list):
        return [str(g).strip() for g in raw_groups if str(g).strip()]
    if isinstance(raw_groups, str):
        text = raw_groups.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    return [str(g).strip() for g in loaded if str(g).strip()]
            except ValueError:
                pass
            inner = text[1:-1].strip()
        else:
            inner = text
        if not inner:
            return []
        tokens = [
            tok.strip().strip("\"'")
            for tok in inner.replace(",", " ").split()
        ]
        return [tok for tok in tokens if tok]
    return []


def decode_cognito_jwt(token: str, settings: Settings) -> dict[str, Any]:
    """Verify and decode a Cognito ID JWT using the pool's JWKS endpoint."""
    if not settings.cognito_user_pool_id or not settings.cognito_client_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication provider is not configured",
        )

    issuer = (
        f"https://cognito-idp.{settings.aws_region}.amazonaws.com/"
        f"{settings.cognito_user_pool_id}"
    )
    jwks_url = f"{issuer}/.well-known/jwks.json"

    try:
        jwk_client = _get_jwks_client(jwks_url)
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=settings.cognito_client_id,
            issuer=issuer,
            options={"require": ["exp", "iss", "sub"]},
        )
    except (InvalidTokenError, Exception) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        ) from exc

    if claims.get("token_use") != "id":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token_use claim",
        )
    return claims


def claims_to_identity(claims: dict[str, Any]) -> DoctorIdentity:
    """Map validated Cognito claims to DoctorIdentity."""
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing subject claim",
        )

    email = claims.get("email") or claims.get("cognito:username") or ""
    full_name = claims.get("name")
    groups = parse_cognito_groups(claims.get("cognito:groups"))

    return DoctorIdentity(
        sub=sub,
        email=str(email),
        full_name=str(full_name) if full_name else None,
        groups=groups,
    )


def get_repository(request: Request) -> DoctorAuthRepository:
    """Resolve the active DoctorAuthRepository from FastAPI app state."""
    return request.app.state.auth_repository


def _extract_id_token(request: Request, header_name: str = "Authorization") -> str:
    """Read raw Cognito ID JWT from the configured header, ignoring all other headers."""
    raw = request.headers.get(header_name)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if header_name.lower() == "authorization":
        scheme, _, token = raw.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        return token.strip()
    token = raw.strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    return token


def get_current_doctor(
    request: Request,
    cfg: Annotated[Settings, Depends(get_settings)],
) -> DoctorIdentity:
    """Extract and cryptographically verify the authenticated user from ID JWT."""
    header_name = getattr(request.app.state, "auth_token_header", "Authorization")
    token = _extract_id_token(request, header_name)
    claims = decode_cognito_jwt(token, cfg)
    return claims_to_identity(claims)


def require_verified_doctor(
    request: Request,
    doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
    repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
) -> DoctorProfile:
    """Router-level SR-11 + VerifiedDoctor group enforcement for all `/clinical/*` routes."""
    route_code = clinical_route_code(request.url.path) or "clinical"
    try:
        profile = repo.get_profile(doctor.sub, consistent_read=True)
    except Exception as exc:
        safe_record_clinical_audit(
            repo,
            sub=doctor.sub,
            event_type="CLINICAL_REQUEST_REFUSED",
            reason_code="other",
            route_code=route_code,
        )
        request.state.clinical_audit_recorded = True
        raise ApiJsonError(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            {"error": "profile_unavailable"},
        ) from exc

    if profile is None or profile.verification_status != "VERIFIED":
        current_status = profile.verification_status if profile else "UNVERIFIED"
        safe_record_clinical_audit(
            repo,
            sub=doctor.sub,
            event_type="CLINICAL_REQUEST_REFUSED",
            reason_code="not_verified",
            route_code=route_code,
        )
        request.state.clinical_audit_recorded = True
        raise ApiJsonError(
            status.HTTP_403_FORBIDDEN,
            {"error": "not_verified", "status": current_status},
        )

    if "VerifiedDoctor" not in doctor.groups:
        safe_record_clinical_audit(
            repo,
            sub=doctor.sub,
            event_type="CLINICAL_REQUEST_REFUSED",
            reason_code="group_missing",
            route_code=route_code,
        )
        request.state.clinical_audit_recorded = True
        raise ApiJsonError(
            status.HTTP_403_FORBIDDEN,
            {"error": "group_missing"},
        )

    request.state.verified_profile = profile
    return profile


def get_verified_profile(request: Request) -> DoctorProfile:
    """Read the verified DoctorProfile attached by `require_verified_doctor`."""
    profile = getattr(request.state, "verified_profile", None)
    if profile is None:
        raise ApiJsonError(
            status.HTTP_403_FORBIDDEN,
            {"error": "not_verified", "status": "UNVERIFIED"},
        )
    return profile


def require_platform_admin(
    request: Request,
    doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
) -> DoctorIdentity:
    """Router-level PlatformAdmin Cognito group enforcement for all `/admin/*` routes."""
    if "PlatformAdmin" not in doctor.groups:
        raise ApiJsonError(
            status.HTTP_403_FORBIDDEN,
            {"error": "admin_group_required"},
        )
    request.state.platform_admin = doctor
    return doctor


def get_platform_admin(request: Request) -> DoctorIdentity:
    """Read the PlatformAdmin DoctorIdentity attached by `require_platform_admin`."""
    admin = getattr(request.state, "platform_admin", None)
    if admin is None:
        raise ApiJsonError(status.HTTP_403_FORBIDDEN, {"error": "admin_group_required"})
    return admin


class CognitoGroupSync:
    """Least-privilege Cognito User Pool group sync + global sign-out for admin actions."""

    def __init__(
        self,
        *,
        user_pool_id: str,
        region_name: str,
        cognito_client: Any | None = None,
    ) -> None:
        self._user_pool_id = user_pool_id.strip()
        self._region_name = region_name
        self._client = cognito_client

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self._user_pool_id:
            return None
        import boto3  # type: ignore[import-not-found, import-untyped]

        self._client = boto3.client("cognito-idp", region_name=self._region_name)
        return self._client

    def add_verified_doctor(self, target_sub: str) -> None:
        client = self._get_client()
        if client is None:
            return
        client.admin_add_user_to_group(
            UserPoolId=self._user_pool_id,
            Username=target_sub,
            GroupName="VerifiedDoctor",
        )

    def remove_verified_doctor(self, target_sub: str, *, global_sign_out: bool = False) -> None:
        client = self._get_client()
        if client is None:
            return
        client.admin_remove_user_from_group(
            UserPoolId=self._user_pool_id,
            Username=target_sub,
            GroupName="VerifiedDoctor",
        )
        if global_sign_out:
            client.admin_user_global_sign_out(
                UserPoolId=self._user_pool_id,
                Username=target_sub,
            )


def build_group_sync(settings: Settings) -> CognitoGroupSync:
    """Create CognitoGroupSync from runtime settings."""
    return CognitoGroupSync(
        user_pool_id=settings.cognito_user_pool_id,
        region_name=settings.aws_region,
    )


def get_group_sync(request: Request) -> CognitoGroupSync:
    """Resolve CognitoGroupSync from FastAPI app state."""
    return request.app.state.cognito_group_sync
