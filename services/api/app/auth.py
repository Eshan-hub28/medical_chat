"""Cognito JWT verification and doctor credential gate dependencies (SR-11)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError, PyJWKClient

from app.config import Settings, get_settings
from app.models import DoctorIdentity, DoctorProfile
from app.repository import DoctorAuthRepository

_bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache(maxsize=8)
def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)


def decode_cognito_jwt(token: str, settings: Settings) -> dict[str, Any]:
    """Verify and decode a Cognito JWT using the pool's JWKS endpoint."""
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

    token_use = claims.get("token_use")
    if token_use not in ("id", "access"):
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
    raw_groups = claims.get("cognito:groups") or []
    groups = [str(g) for g in raw_groups] if isinstance(raw_groups, list) else []

    return DoctorIdentity(
        sub=sub,
        email=str(email),
        full_name=str(full_name) if full_name else None,
        groups=groups,
    )


def get_repository(request: Request) -> DoctorAuthRepository:
    """Resolve the active DoctorAuthRepository from FastAPI app state."""
    return request.app.state.auth_repository


def get_current_doctor(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> DoctorIdentity:
    """Extract and validate the authenticated doctor from Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    claims = decode_cognito_jwt(credentials.credentials, cfg)
    return claims_to_identity(claims)


def require_verified_doctor(
    doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
    repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
) -> DoctorProfile:
    """Enforce SR-11: block unverified/pending/rejected doctors from clinical tools."""
    profile = repo.get_profile(doctor.sub)
    if profile is None or profile.verification_status != "VERIFIED":
        current_status = profile.verification_status if profile else "UNVERIFIED"
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"SR-11 scope guard: verified medical registration required "
                f"(current status: {current_status})"
            ),
        )
    return profile


def require_clinical_reviewer(
    doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
) -> DoctorIdentity:
    """Restrict administrative verification decisions to ClinicalReviewer group."""
    if "ClinicalReviewer" not in doctor.groups:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="ClinicalReviewer role required",
        )
    return doctor
