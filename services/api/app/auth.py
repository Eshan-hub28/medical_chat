"""Cognito JWT verification, Cognito group sync, and SR-11 / PlatformAdmin dependencies."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from jwt import InvalidTokenError, PyJWKClient

from app.config import Settings, get_settings
from app.models import DoctorIdentity, DoctorProfile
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


def install_safe_validation_handler(application: FastAPI) -> None:
    """Return 422 with safe field locations/types only (no input, ctx, or extra keys)."""

    @application.exception_handler(RequestValidationError)
    def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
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
    try:
        profile = repo.get_profile(doctor.sub, consistent_read=True)
    except Exception as exc:
        raise ApiJsonError(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            {"error": "profile_unavailable"},
        ) from exc

    if profile is None or profile.verification_status != "VERIFIED":
        current_status = profile.verification_status if profile else "UNVERIFIED"
        raise ApiJsonError(
            status.HTTP_403_FORBIDDEN,
            {"error": "not_verified", "status": current_status},
        )

    if "VerifiedDoctor" not in doctor.groups:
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
