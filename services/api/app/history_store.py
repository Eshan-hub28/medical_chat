"""Server-side clinical chat history storage (DynamoDB + local SQLite mirror)."""

from __future__ import annotations

import base64
import json
import logging
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from app.config import Settings
from app.models import (
    HistoryCitationMetadata,
    HistoryConversationDetailResponse,
    HistoryConversationHeader,
    HistoryListResponse,
    HistoryTurn,
)
from app.repository import dynamodb_boto_config

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.guardrails import normalize_safety_text  # noqa: E402

logger = logging.getLogger(__name__)

CHAT_HISTORY_RETENTION_SECONDS = 90 * 86400
MAX_QUESTION_CHARS = 4000
MAX_TITLE_CHARS = 80
MAX_ANSWER_BYTES = 50 * 1024
STORAGE_TRUNCATED_MARKER = "\n[truncated for storage]"
MAX_STORED_CITATIONS = 20
BATCH_DELETE_CHUNK_SIZE = 25
BATCH_DELETE_MAX_RETRIES = 5

UUID_V4_PATTERN = (
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-4[0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
)
UUID_V4_RE = re.compile(UUID_V4_PATTERN)
_PATIENT_CONTEXT_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:\[Patient context:[^\[\]]*\]\s*)+"
    r"|(?:<patient_context>.*?</patient_context>\s*)+"
    r"|(?:Patient context:\s*[^\n]*(?:\n+|$))"
    r")+",
    re.IGNORECASE | re.DOTALL,
)
_PATIENT_CONTEXT_DETECT_RE = re.compile(
    r"<\s*/?\s*patient[\s_\-]*context"
    r"|\bpatient[\s_\-]*context\s*[\]:=;>\-\u2013\u2014]"
    r"|(?:[*_]*\[\s*[^\[\]:\n]*(?:\bpt(?:[\s_\-]*context)?\b|\bpatient|context\b|\bdetails\b)[^\[\]:\n]*:)",
    re.IGNORECASE,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def strip_patient_context(question_text: str) -> str:
    """Remove any structured patient-context prefix before persisting to history (D-039)."""
    cleaned = _PATIENT_CONTEXT_PREFIX_RE.sub("", question_text or "")
    return cleaned.strip()


def has_patient_context_marker(text: str) -> bool:
    """Detect patient-context markers after G3/H5 normalization (B3)."""
    normalized = normalize_safety_text(text or "")
    return bool(_PATIENT_CONTEXT_DETECT_RE.search(normalized))


def clean_and_check_patient_context(text: str) -> str | None:
    """Normalize raw text and refuse with None if any patient-context marker is present (D-044)."""
    raw = (text or "").strip()
    if not raw:
        return ""
    normalized = normalize_safety_text(raw).strip()
    if not normalized:
        return ""
    if _PATIENT_CONTEXT_DETECT_RE.search(normalized):
        return None
    return raw


def derive_conversation_title(question_text: str) -> str:
    """Return single-line title (max 80 chars) from first clinical question without context."""
    stripped = strip_patient_context(question_text)
    single_line = " ".join(stripped.split())
    if not single_line:
        return "Clinical consultation"
    return single_line[:MAX_TITLE_CHARS]


def cap_question_text(question_text: str) -> str:
    return strip_patient_context(question_text)[:MAX_QUESTION_CHARS]


def cap_answer_bytes(answer_text: str, max_bytes: int = MAX_ANSWER_BYTES) -> str:
    """Cap UTF-8 encoded answer_text at `max_bytes`, appending storage marker if cut."""
    encoded = answer_text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return answer_text
    marker_bytes = STORAGE_TRUNCATED_MARKER.encode("utf-8")
    keep_bytes = max(0, max_bytes - len(marker_bytes))
    prefix = encoded[:keep_bytes].decode("utf-8", errors="ignore").rstrip()
    return f"{prefix}{STORAGE_TRUNCATED_MARKER}"


def sanitize_citations_metadata(citations: Sequence[Any]) -> list[HistoryCitationMetadata]:
    """Extract metadata-only citation summaries (max 20, NEVER passage text)."""
    out: list[HistoryCitationMetadata] = []
    for raw in list(citations)[:MAX_STORED_CITATIONS]:
        if isinstance(raw, dict):
            chunk_id = str(raw.get("chunk_id") or "")
            title = str(raw.get("title") or "")
            source_org = str(raw.get("source_org") or "")
            year_val = raw.get("year")
            section = str(raw.get("section") or raw.get("parent_section") or "")
            source_url = str(raw.get("source_url") or "")
            evidence_tier = raw.get("evidence_tier", 6)
            lic = str(raw.get("license") or "")
            commercial_use = raw.get("commercial_use")
            needs_freshness = bool(raw.get("needs_freshness_review", False))
        else:
            chunk_id = str(getattr(raw, "chunk_id", "") or "")
            title = str(getattr(raw, "title", "") or "")
            source_org = str(getattr(raw, "source_org", "") or "")
            year_val = getattr(raw, "year", None)
            section = str(
                getattr(raw, "section", None) or getattr(raw, "parent_section", "") or ""
            )
            source_url = str(getattr(raw, "source_url", "") or "")
            evidence_tier = getattr(raw, "evidence_tier", 6)
            lic = str(getattr(raw, "license", "") or "")
            commercial_use = getattr(raw, "commercial_use", None)
            needs_freshness = bool(getattr(raw, "needs_freshness_review", False))

        if not chunk_id:
            continue
        out.append(
            HistoryCitationMetadata(
                chunk_id=chunk_id,
                title=title,
                source_org=source_org,
                year=int(year_val) if year_val is not None else None,
                section=section,
                source_url=source_url,
                evidence_tier=int(evidence_tier) if evidence_tier is not None else 6,
                license=lic,
                commercial_use=(
                    bool(commercial_use) if commercial_use is not None else None
                ),
                needs_freshness_review=needs_freshness,
            )
        )
    return out


def _encode_offset_token(offset: int) -> str:
    raw = json.dumps({"offset": int(offset)}).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_offset_token(token: str | None) -> int:
    if not token:
        return 0
    try:
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
        parsed = json.loads(raw.decode("utf-8"))
        offset = int(parsed.get("offset", 0))
        return max(0, offset)
    except Exception:
        return 0


_dynamodb_boto_config = dynamodb_boto_config


class ChatHistoryStore(Protocol):
    """Persistence contract for server-side per-doctor chat history."""

    def save_turn(
        self,
        *,
        sub: str,
        conv_id: str,
        question_text: str,
        answer_text: str,
        specialty: str,
        citations: Sequence[Any],
        cited_chunk_ids: Sequence[str],
        honesty_flag_codes: Sequence[str],
        red_flag_category: str | None,
        index_version: str,
        truncated: bool,
        fallback_used: bool,
        now_dt: datetime | None = None,
    ) -> tuple[HistoryConversationHeader, HistoryTurn]: ...

    def list_conversations(
        self,
        *,
        sub: str,
        limit: int = 20,
        next_token: str | None = None,
        now_epoch: int | None = None,
    ) -> HistoryListResponse: ...

    def get_conversation(
        self,
        *,
        sub: str,
        conv_id: str,
        now_epoch: int | None = None,
    ) -> HistoryConversationDetailResponse | None: ...

    def delete_conversation(self, *, sub: str, conv_id: str) -> int: ...

    def delete_all_history(self, *, sub: str) -> int: ...


class SqliteChatHistoryStore:
    """Local-dev and unit-test SQLite mirror of ChatHistoryTable."""

    def __init__(self, db_path: str) -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_history_conversations (
                    sub TEXT NOT NULL,
                    item_sk TEXT NOT NULL,
                    conv_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    turn_count INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    PRIMARY KEY (sub, item_sk)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_history_turns (
                    sub TEXT NOT NULL,
                    item_sk TEXT NOT NULL,
                    conv_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    question_text TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    cited_chunk_ids_json TEXT NOT NULL,
                    honesty_flag_codes_json TEXT NOT NULL,
                    red_flag_category TEXT,
                    index_version TEXT NOT NULL,
                    truncated INTEGER NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    PRIMARY KEY (sub, item_sk)
                )
                """
            )

    def save_turn(
        self,
        *,
        sub: str,
        conv_id: str,
        question_text: str,
        answer_text: str,
        specialty: str,
        citations: Sequence[Any],
        cited_chunk_ids: Sequence[str],
        honesty_flag_codes: Sequence[str],
        red_flag_category: str | None,
        index_version: str,
        truncated: bool,
        fallback_used: bool,
        now_dt: datetime | None = None,
    ) -> tuple[HistoryConversationHeader, HistoryTurn]:
        dt = now_dt or _utc_now()
        now_iso = _iso_utc(dt)
        expires_at = int(dt.timestamp()) + CHAT_HISTORY_RETENTION_SECONDS
        header_sk = f"CONV#{conv_id}"
        capped_q = cap_question_text(question_text)
        capped_a = cap_answer_bytes(answer_text)
        meta_cites = sanitize_citations_metadata(citations)
        spec_val = (
            (specialty or "General / Internal Medicine").strip()
            or "General / Internal Medicine"
        )
        title_candidate = derive_conversation_title(capped_q)

        with self._conn:
            existing = self._conn.execute(
                "SELECT * FROM chat_history_conversations WHERE sub = ? AND item_sk = ?",
                (sub, header_sk),
            ).fetchone()
            if existing is None:
                turn_count = 1
                created_at = now_iso
                title = title_candidate
                self._conn.execute(
                    """
                    INSERT INTO chat_history_conversations (
                        sub, item_sk, conv_id, title, specialty,
                        created_at, updated_at, turn_count, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sub,
                        header_sk,
                        conv_id,
                        title,
                        spec_val,
                        created_at,
                        now_iso,
                        turn_count,
                        expires_at,
                    ),
                )
            else:
                turn_count = int(existing["turn_count"]) + 1
                created_at = str(existing["created_at"])
                title = str(existing["title"])
                self._conn.execute(
                    """
                    UPDATE chat_history_conversations
                    SET specialty = ?, updated_at = ?, turn_count = ?, expires_at = ?
                    WHERE sub = ? AND item_sk = ?
                    """,
                    (spec_val, now_iso, turn_count, expires_at, sub, header_sk),
                )

            seq4 = f"{turn_count % 10000:04d}"
            turn_id = f"{now_iso}#{seq4}#{uuid4().hex[:6]}"
            turn_sk = f"TURN#{conv_id}#{now_iso}#{seq4}"
            self._conn.execute(
                """
                INSERT INTO chat_history_turns (
                    sub, item_sk, conv_id, turn_id, question_text, answer_text,
                    citations_json, cited_chunk_ids_json, honesty_flag_codes_json,
                    red_flag_category, index_version, truncated, fallback_used,
                    created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sub,
                    turn_sk,
                    conv_id,
                    turn_id,
                    capped_q,
                    capped_a,
                    json.dumps([c.model_dump() for c in meta_cites]),
                    json.dumps([str(cid) for cid in cited_chunk_ids]),
                    json.dumps([str(f) for f in honesty_flag_codes if f]),
                    red_flag_category,
                    index_version,
                    1 if truncated else 0,
                    1 if fallback_used else 0,
                    now_iso,
                    expires_at,
                ),
            )

        header = HistoryConversationHeader(
            conv_id=conv_id,
            title=title,
            specialty=spec_val,
            created_at=created_at,
            updated_at=now_iso,
            turn_count=turn_count,
            expires_at=expires_at,
        )
        turn = HistoryTurn(
            conv_id=conv_id,
            turn_id=turn_id,
            question_text=capped_q,
            answer_text=capped_a,
            citations=meta_cites,
            cited_chunk_ids=[str(cid) for cid in cited_chunk_ids],
            honesty_flag_codes=[str(f) for f in honesty_flag_codes if f],
            red_flag_category=red_flag_category,
            index_version=index_version,
            truncated=bool(truncated),
            fallback_used=bool(fallback_used),
            created_at=now_iso,
            expires_at=expires_at,
        )
        return header, turn

    def list_conversations(
        self,
        *,
        sub: str,
        limit: int = 20,
        next_token: str | None = None,
        now_epoch: int | None = None,
    ) -> HistoryListResponse:
        now_ts = int(now_epoch if now_epoch is not None else _utc_now().timestamp())
        clamped_limit = max(1, min(50, int(limit)))
        offset = _decode_offset_token(next_token)
        rows = self._conn.execute(
            """
            SELECT * FROM chat_history_conversations
            WHERE sub = ? AND expires_at > ?
            ORDER BY updated_at DESC
            """,
            (sub, now_ts),
        ).fetchall()
        page_rows = rows[offset : offset + clamped_limit]
        next_cursor = (
            _encode_offset_token(offset + clamped_limit)
            if offset + clamped_limit < len(rows)
            else None
        )
        conversations = [
            HistoryConversationHeader(
                conv_id=str(r["conv_id"]),
                title=str(r["title"]),
                specialty=str(r["specialty"]),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
                turn_count=int(r["turn_count"]),
                expires_at=int(r["expires_at"]),
            )
            for r in page_rows
        ]
        return HistoryListResponse(conversations=conversations, next_token=next_cursor)

    def get_conversation(
        self,
        *,
        sub: str,
        conv_id: str,
        now_epoch: int | None = None,
    ) -> HistoryConversationDetailResponse | None:
        now_ts = int(now_epoch if now_epoch is not None else _utc_now().timestamp())
        header_row = self._conn.execute(
            """
            SELECT * FROM chat_history_conversations
            WHERE sub = ? AND item_sk = ? AND expires_at > ?
            """,
            (sub, f"CONV#{conv_id}", now_ts),
        ).fetchone()
        if header_row is None:
            return None

        turn_rows = self._conn.execute(
            """
            SELECT * FROM chat_history_turns
            WHERE sub = ? AND item_sk LIKE ? AND expires_at > ?
            ORDER BY item_sk ASC
            """,
            (sub, f"TURN#{conv_id}#%", now_ts),
        ).fetchall()
        if not turn_rows:
            return None

        header = HistoryConversationHeader(
            conv_id=str(header_row["conv_id"]),
            title=str(header_row["title"]),
            specialty=str(header_row["specialty"]),
            created_at=str(header_row["created_at"]),
            updated_at=str(header_row["updated_at"]),
            turn_count=int(header_row["turn_count"]),
            expires_at=int(header_row["expires_at"]),
        )
        turns = [
            HistoryTurn(
                conv_id=str(r["conv_id"]),
                turn_id=str(r["turn_id"]),
                question_text=str(r["question_text"]),
                answer_text=str(r["answer_text"]),
                citations=[
                    HistoryCitationMetadata(**c)
                    for c in json.loads(str(r["citations_json"]))
                ],
                cited_chunk_ids=json.loads(str(r["cited_chunk_ids_json"])),
                honesty_flag_codes=json.loads(str(r["honesty_flag_codes_json"])),
                red_flag_category=r["red_flag_category"],
                index_version=str(r["index_version"]),
                truncated=bool(r["truncated"]),
                fallback_used=bool(r["fallback_used"]),
                created_at=str(r["created_at"]),
                expires_at=int(r["expires_at"]),
            )
            for r in turn_rows
        ]
        return HistoryConversationDetailResponse(conversation=header, turns=turns)

    def delete_conversation(self, *, sub: str, conv_id: str) -> int:
        with self._conn:
            cur_turns = self._conn.execute(
                "DELETE FROM chat_history_turns WHERE sub = ? AND item_sk LIKE ?",
                (sub, f"TURN#{conv_id}#%"),
            )
            cur_hdr = self._conn.execute(
                "DELETE FROM chat_history_conversations WHERE sub = ? AND item_sk = ?",
                (sub, f"CONV#{conv_id}"),
            )
        return int(cur_turns.rowcount + cur_hdr.rowcount)

    def delete_all_history(self, *, sub: str) -> int:
        with self._conn:
            cur_turns = self._conn.execute(
                "DELETE FROM chat_history_turns WHERE sub = ?",
                (sub,),
            )
            cur_hdr = self._conn.execute(
                "DELETE FROM chat_history_conversations WHERE sub = ?",
                (sub,),
            )
        return int(cur_turns.rowcount + cur_hdr.rowcount)


class DynamoChatHistoryStore:
    """AWS DynamoDB store for `docpedia-chat-dev-chat-history`."""

    def __init__(
        self,
        *,
        table_name: str,
        region_name: str,
        ddb_resource: Any | None = None,
        sleep_fn: Callable[[float], Any] = time.sleep,
    ) -> None:
        if ddb_resource is None:
            import boto3  # type: ignore[import-not-found, import-untyped]

            ddb_resource = boto3.resource(
                "dynamodb",
                region_name=region_name,
                config=_dynamodb_boto_config(),
            )
        self._ddb_resource = ddb_resource
        self._table_name = table_name
        self._table = ddb_resource.Table(table_name)
        self._sleep = sleep_fn

    def _query_all(self, **query_kwargs: Any) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        resp = self._table.query(**query_kwargs)
        items.extend(resp.get("Items", []))
        while "LastEvaluatedKey" in resp:
            query_kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
            resp = self._table.query(**query_kwargs)
            items.extend(resp.get("Items", []))
        return items

    def _batch_delete_keys(self, keys: list[dict[str, str]]) -> int:
        if not keys:
            return 0
        batch_write = getattr(self._ddb_resource, "batch_write_item", None)
        if batch_write is None:
            batch_write = self._table.meta.client.batch_write_item

        deleted = 0
        for idx in range(0, len(keys), BATCH_DELETE_CHUNK_SIZE):
            chunk = keys[idx : idx + BATCH_DELETE_CHUNK_SIZE]
            pending: list[dict[str, Any]] = [
                {"DeleteRequest": {"Key": k}} for k in chunk
            ]
            attempt = 0
            while pending:
                resp = batch_write(RequestItems={self._table_name: pending})
                unprocessed = resp.get("UnprocessedItems", {}).get(self._table_name, [])
                deleted += len(pending) - len(unprocessed)
                if not unprocessed:
                    break
                attempt += 1
                if attempt >= BATCH_DELETE_MAX_RETRIES:
                    raise RuntimeError("history_batch_delete_unprocessed")
                self._sleep(0.05 * (2 ** (attempt - 1)))
                pending = unprocessed
        return deleted

    def save_turn(
        self,
        *,
        sub: str,
        conv_id: str,
        question_text: str,
        answer_text: str,
        specialty: str,
        citations: Sequence[Any],
        cited_chunk_ids: Sequence[str],
        honesty_flag_codes: Sequence[str],
        red_flag_category: str | None,
        index_version: str,
        truncated: bool,
        fallback_used: bool,
        now_dt: datetime | None = None,
    ) -> tuple[HistoryConversationHeader, HistoryTurn]:
        dt = now_dt or _utc_now()
        now_iso = _iso_utc(dt)
        expires_at = int(dt.timestamp()) + CHAT_HISTORY_RETENTION_SECONDS
        header_sk = f"CONV#{conv_id}"
        capped_q = cap_question_text(question_text)
        capped_a = cap_answer_bytes(answer_text)
        meta_cites = sanitize_citations_metadata(citations)
        spec_val = (
            (specialty or "General / Internal Medicine").strip()
            or "General / Internal Medicine"
        )
        title_candidate = derive_conversation_title(capped_q)

        upd_resp = self._table.update_item(
            Key={"sub": sub, "item_sk": header_sk},
            UpdateExpression=(
                "SET #conv_id = :cid, "
                "#title = if_not_exists(#title, :title), "
                "#specialty = :spec, "
                "#created_at = if_not_exists(#created_at, :now_iso), "
                "#updated_at = :now_iso, "
                "#expires_at = :exp "
                "ADD #turn_count :one"
            ),
            ExpressionAttributeNames={
                "#conv_id": "conv_id",
                "#title": "title",
                "#specialty": "specialty",
                "#created_at": "created_at",
                "#updated_at": "updated_at",
                "#expires_at": "expires_at",
                "#turn_count": "turn_count",
            },
            ExpressionAttributeValues={
                ":cid": conv_id,
                ":title": title_candidate,
                ":spec": spec_val,
                ":now_iso": now_iso,
                ":exp": expires_at,
                ":one": 1,
            },
            ReturnValues="ALL_NEW",
        )
        attrs = upd_resp.get("Attributes", {})
        turn_count = int(attrs.get("turn_count", 1))
        created_at = str(attrs.get("created_at", now_iso))
        title = str(attrs.get("title", title_candidate))
        seq4 = f"{turn_count % 10000:04d}"
        turn_id = f"{now_iso}#{seq4}#{uuid4().hex[:6]}"
        turn_sk = f"TURN#{conv_id}#{now_iso}#{seq4}"

        flag_codes = [str(f) for f in honesty_flag_codes if f]
        cited_ids = [str(cid) for cid in cited_chunk_ids]
        turn_item: dict[str, Any] = {
            "sub": sub,
            "item_sk": turn_sk,
            "conv_id": conv_id,
            "turn_id": turn_id,
            "question_text": capped_q,
            "answer_text": capped_a,
            "citations": [c.model_dump() for c in meta_cites],
            "cited_chunk_ids": cited_ids,
            "honesty_flag_codes": flag_codes,
            "red_flag_category": red_flag_category,
            "index_version": index_version,
            "truncated": bool(truncated),
            "fallback_used": bool(fallback_used),
            "created_at": now_iso,
            "expires_at": expires_at,
        }
        self._table.put_item(Item=turn_item)

        header = HistoryConversationHeader(
            conv_id=conv_id,
            title=title,
            specialty=spec_val,
            created_at=created_at,
            updated_at=now_iso,
            turn_count=turn_count,
            expires_at=expires_at,
        )
        turn = HistoryTurn(
            conv_id=conv_id,
            turn_id=turn_id,
            question_text=capped_q,
            answer_text=capped_a,
            citations=meta_cites,
            cited_chunk_ids=cited_ids,
            honesty_flag_codes=flag_codes,
            red_flag_category=red_flag_category,
            index_version=index_version,
            truncated=bool(truncated),
            fallback_used=bool(fallback_used),
            created_at=now_iso,
            expires_at=expires_at,
        )
        return header, turn

    def list_conversations(
        self,
        *,
        sub: str,
        limit: int = 20,
        next_token: str | None = None,
        now_epoch: int | None = None,
    ) -> HistoryListResponse:
        now_ts = int(now_epoch if now_epoch is not None else _utc_now().timestamp())
        clamped_limit = max(1, min(50, int(limit)))
        offset = _decode_offset_token(next_token)

        items = self._query_all(
            KeyConditionExpression="#sub = :s AND begins_with(#item_sk, :p)",
            ExpressionAttributeNames={"#sub": "sub", "#item_sk": "item_sk"},
            ExpressionAttributeValues={":s": sub, ":p": "CONV#"},
        )
        active = [
            HistoryConversationHeader(
                conv_id=str(it["conv_id"]),
                title=str(it["title"]),
                specialty=str(it.get("specialty", "General / Internal Medicine")),
                created_at=str(it["created_at"]),
                updated_at=str(it["updated_at"]),
                turn_count=int(it.get("turn_count", 0)),
                expires_at=int(it["expires_at"]),
            )
            for it in items
            if int(it.get("expires_at", 0)) > now_ts
        ]
        active.sort(key=lambda c: c.updated_at, reverse=True)
        page = active[offset : offset + clamped_limit]
        next_cursor = (
            _encode_offset_token(offset + clamped_limit)
            if offset + clamped_limit < len(active)
            else None
        )
        return HistoryListResponse(conversations=page, next_token=next_cursor)

    def get_conversation(
        self,
        *,
        sub: str,
        conv_id: str,
        now_epoch: int | None = None,
    ) -> HistoryConversationDetailResponse | None:
        now_ts = int(now_epoch if now_epoch is not None else _utc_now().timestamp())
        hdr_resp = self._table.get_item(Key={"sub": sub, "item_sk": f"CONV#{conv_id}"})
        hdr_item = hdr_resp.get("Item")
        if not hdr_item or int(hdr_item.get("expires_at", 0)) <= now_ts:
            return None

        raw_turns = self._query_all(
            KeyConditionExpression="#sub = :s AND begins_with(#item_sk, :p)",
            ExpressionAttributeNames={"#sub": "sub", "#item_sk": "item_sk"},
            ExpressionAttributeValues={":s": sub, ":p": f"TURN#{conv_id}#"},
            ScanIndexForward=True,
        )
        turns: list[HistoryTurn] = []
        for it in raw_turns:
            if int(it.get("expires_at", 0)) <= now_ts:
                continue
            turns.append(
                HistoryTurn(
                    conv_id=str(it["conv_id"]),
                    turn_id=str(it["turn_id"]),
                    question_text=str(it["question_text"]),
                    answer_text=str(it["answer_text"]),
                    citations=sanitize_citations_metadata(it.get("citations", [])),
                    cited_chunk_ids=[str(x) for x in it.get("cited_chunk_ids", [])],
                    honesty_flag_codes=[str(x) for x in it.get("honesty_flag_codes", [])],
                    red_flag_category=it.get("red_flag_category"),
                    index_version=str(it.get("index_version", "pgvector-v1")),
                    truncated=bool(it.get("truncated", False)),
                    fallback_used=bool(it.get("fallback_used", False)),
                    created_at=str(it["created_at"]),
                    expires_at=int(it["expires_at"]),
                )
            )
        if not turns:
            return None

        header = HistoryConversationHeader(
            conv_id=str(hdr_item["conv_id"]),
            title=str(hdr_item["title"]),
            specialty=str(hdr_item.get("specialty", "General / Internal Medicine")),
            created_at=str(hdr_item["created_at"]),
            updated_at=str(hdr_item["updated_at"]),
            turn_count=int(hdr_item.get("turn_count", len(turns))),
            expires_at=int(hdr_item["expires_at"]),
        )
        return HistoryConversationDetailResponse(conversation=header, turns=turns)

    def delete_conversation(self, *, sub: str, conv_id: str) -> int:
        keys: list[dict[str, str]] = []
        hdr = self._table.get_item(
            Key={"sub": sub, "item_sk": f"CONV#{conv_id}"},
            ProjectionExpression="#sub, #item_sk",
            ExpressionAttributeNames={"#sub": "sub", "#item_sk": "item_sk"},
        ).get("Item")
        if hdr:
            keys.append({"sub": str(hdr["sub"]), "item_sk": str(hdr["item_sk"])})

        turn_keys = self._query_all(
            KeyConditionExpression="#sub = :s AND begins_with(#item_sk, :p)",
            ExpressionAttributeValues={":s": sub, ":p": f"TURN#{conv_id}#"},
            ProjectionExpression="#sub, #item_sk",
            ExpressionAttributeNames={"#sub": "sub", "#item_sk": "item_sk"},
        )
        for row in turn_keys:
            keys.append({"sub": str(row["sub"]), "item_sk": str(row["item_sk"])})

        return self._batch_delete_keys(keys)

    def delete_all_history(self, *, sub: str) -> int:
        rows = self._query_all(
            KeyConditionExpression="#sub = :s",
            ExpressionAttributeValues={":s": sub},
            ProjectionExpression="#sub, #item_sk",
            ExpressionAttributeNames={"#sub": "sub", "#item_sk": "item_sk"},
        )
        keys = [{"sub": str(r["sub"]), "item_sk": str(r["item_sk"])} for r in rows]
        return self._batch_delete_keys(keys)


def build_history_store(settings: Settings) -> ChatHistoryStore:
    """Create the appropriate chat history store for AWS or local development."""
    if settings.chat_history_table:
        return DynamoChatHistoryStore(
            table_name=settings.chat_history_table,
            region_name=settings.aws_region,
        )
    return SqliteChatHistoryStore(settings.local_auth_db_path)


def filter_cited_citations(
    citations: Sequence[Any], cited_chunk_ids: Sequence[str]
) -> list[Any]:
    """Return only citation items whose chunk_id was actually cited."""
    cited_set = {str(cid) for cid in cited_chunk_ids if str(cid)}
    if not cited_set:
        return []
    filtered: list[Any] = []
    for raw in citations:
        cid = (
            raw.get("chunk_id")
            if isinstance(raw, dict)
            else getattr(raw, "chunk_id", None)
        )
        if cid is not None and str(cid) in cited_set:
            filtered.append(raw)
    return filtered


def persist_completed_turn(
    store: ChatHistoryStore | None,
    *,
    sub: str,
    conv_id: str,
    question_text: str,
    answer_text: str,
    specialty: str,
    citations: Sequence[Any],
    cited_chunk_ids: Sequence[str],
    honesty_flag_codes: Sequence[str],
    red_flag_category: str | None,
    index_version: str,
    truncated: bool,
    fallback_used: bool,
) -> bool:
    """Best-effort persistence for one completed gated Q&A turn (never breaks answer)."""
    if store is None:
        return False
    cited_only = filter_cited_citations(citations, cited_chunk_ids)
    try:
        store.save_turn(
            sub=sub,
            conv_id=conv_id,
            question_text=question_text,
            answer_text=answer_text,
            specialty=specialty,
            citations=cited_only,
            cited_chunk_ids=cited_chunk_ids,
            honesty_flag_codes=honesty_flag_codes,
            red_flag_category=red_flag_category,
            index_version=index_version,
            truncated=truncated,
            fallback_used=fallback_used,
        )
        return True
    except Exception as exc:
        logger.warning("history_write_failed error_class=%s", type(exc).__name__)
        return False
