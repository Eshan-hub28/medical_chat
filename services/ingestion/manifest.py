"""Strict manifest schema, SHA-256 verification, and commercial licence gate (Rule 12)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LicenseStatus = Literal["allowed", "hold"]
IngestionMode = Literal["commercial", "dev-hold"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NON_COMMERCIAL_MARKERS = (
    "by-nc",
    "cc-nc",
    "non-commercial",
    "noncommercial",
    "ddinter",
    "free-to-read",
    "paste_official",
)


class ManifestSource(BaseModel):
    """Single source entry in data/manifest.json (Execution Plan Sections 2.2 & 7 D0/D1)."""

    model_config = ConfigDict(extra="ignore")

    source_id: str = Field(min_length=2, max_length=160)
    source_org: str = Field(min_length=2, max_length=120)
    title: str = Field(min_length=2, max_length=240)
    specialty: str = Field(min_length=2, max_length=120)
    region: str = Field(min_length=2, max_length=64)
    year: int = Field(ge=1990, le=2100)
    evidence_grade: str = Field(min_length=2, max_length=120)
    evidence_tier: int = Field(ge=1, le=6)
    license: str = Field(min_length=2, max_length=240)
    commercial_use: bool
    license_status: LicenseStatus
    refresh_schedule: str = Field(min_length=2, max_length=64)
    owner: str = Field(min_length=2, max_length=120)
    source_url: str = Field(min_length=8, max_length=512)
    retrieved_date: date
    review_by_date: date
    local_path: str = Field(min_length=2, max_length=300)
    sha256: str = Field(min_length=64, max_length=64)
    topic_key: str | None = Field(default=None, max_length=120)
    direction: str | None = Field(default=None, max_length=120)

    @field_validator(
        "source_id",
        "source_org",
        "title",
        "specialty",
        "region",
        "evidence_grade",
        "license",
        "refresh_schedule",
        "owner",
        "local_path",
    )
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned

    @field_validator("source_url")
    @classmethod
    def _valid_http_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            raise ValueError("source_url must start with http:// or https://")
        return cleaned

    @field_validator("sha256")
    @classmethod
    def _valid_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_RE.match(normalized):
            raise ValueError("sha256 must be a 64-character lowercase hex digest")
        return normalized

    @model_validator(mode="after")
    def _enforce_license_consistency(self) -> ManifestSource:
        lower_license = self.license.lower()
        lower_id = self.source_id.lower()
        lower_org = self.source_org.lower()

        if "ddinter" in lower_id or "ddinter" in lower_org or "ddinter" in lower_license:
            if self.commercial_use or self.license_status == "allowed":
                raise ValueError(
                    "DDInter is prohibited for commercial ingestion without written permission"
                )

        if self.license_status == "allowed" and not self.commercial_use:
            raise ValueError("license_status='allowed' requires commercial_use=True")

        cleaned_license = lower_license.replace("cc by-nc excluded", "")
        if self.commercial_use and any(
            marker in cleaned_license for marker in _NON_COMMERCIAL_MARKERS
        ):
            raise ValueError(
                f"commercial_use=True conflicts with non-commercial/unverified license: "
                f"{self.license}"
            )
        return self


class Manifest(BaseModel):
    """Top-level manifest container."""

    generated_on: date
    sources: list[ManifestSource] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_source_ids(self) -> Manifest:
        seen: set[str] = set()
        for src in self.sources:
            if src.source_id in seen:
                raise ValueError(f"Duplicate source_id in manifest: {src.source_id}")
            seen.add(src.source_id)
        return self


class BlockedSource(BaseModel):
    """Record of a manifest entry skipped/blocked by the commercial licence gate."""

    source_id: str
    source_org: str
    license_status: str
    commercial_use: bool
    reason: str


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def load_and_validate_manifest(manifest_path: Path) -> Manifest:
    """Load and strictly validate data/manifest.json."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return Manifest.model_validate(raw)


def filter_manifest_sources(
    manifest: Manifest,
    *,
    mode: IngestionMode = "commercial",
) -> tuple[list[ManifestSource], list[BlockedSource]]:
    """Apply Rule 12 licence gate based on ingestion mode.

    - commercial (default): allows ONLY commercial_use=True AND license_status='allowed'.
    - dev-hold: additionally allows local hold guidelines (e.g., ICMR/WHO) for offline
      accuracy testing, while STILL blocking DDInter permanently.
    """
    allowed: list[ManifestSource] = []
    blocked: list[BlockedSource] = []

    for src in manifest.sources:
        lower_ident = f"{src.source_id} {src.source_org} {src.license}".lower()
        if "ddinter" in lower_ident:
            blocked.append(
                BlockedSource(
                    source_id=src.source_id,
                    source_org=src.source_org,
                    license_status=src.license_status,
                    commercial_use=src.commercial_use,
                    reason="DDInter is permanently blocked without written commercial permission",
                )
            )
            continue

        if mode == "commercial":
            if src.commercial_use and src.license_status == "allowed":
                allowed.append(src)
            else:
                blocked.append(
                    BlockedSource(
                        source_id=src.source_id,
                        source_org=src.source_org,
                        license_status=src.license_status,
                        commercial_use=src.commercial_use,
                        reason=(
                            f"Blocked in commercial mode (commercial_use={src.commercial_use}, "
                            f"license_status={src.license_status})"
                        ),
                    )
                )
        elif mode == "dev-hold":
            allowed.append(src)
        else:
            raise ValueError(f"Unsupported ingestion mode: {mode}")

    return allowed, blocked
