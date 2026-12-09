"""Per-doctor server-side clinical chat history routes (`/history`)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status

from app.auth import (
    get_current_doctor,
    get_repository,
    get_verified_profile,
    require_verified_doctor,
)
from app.history_store import UUID_V4_PATTERN, ChatHistoryStore
from app.models import (
    DoctorIdentity,
    DoctorProfile,
    HistoryConversationDetailResponse,
    HistoryDeleteResponse,
    HistoryListResponse,
)
from app.repository import DoctorAuthRepository


def get_history_store(request: Request) -> ChatHistoryStore:
    """Resolve the active ChatHistoryStore from FastAPI app state."""
    return request.app.state.chat_history_store


def create_history_router() -> APIRouter:
    """Create `/history` routes (verified-doctor read access; owner-only deletes)."""
    router = APIRouter(tags=["history"])

    read_router = APIRouter(
        prefix="/history",
        dependencies=[Depends(require_verified_doctor)],
    )
    delete_router = APIRouter(
        prefix="/history",
        dependencies=[Depends(get_current_doctor)],
    )

    @read_router.get(
        "",
        response_model=HistoryListResponse,
        summary="List caller's saved clinical conversations (newest first, <=90 days)",
    )
    def list_my_conversations(
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
        store: Annotated[ChatHistoryStore, Depends(get_history_store)],
        limit: Annotated[int, Query(ge=1, le=50)] = 20,
        next_token: Annotated[str | None, Query()] = None,
    ) -> HistoryListResponse:
        return store.list_conversations(
            sub=verified_profile.sub,
            limit=limit,
            next_token=next_token,
        )

    @read_router.get(
        "/{conv_id}",
        response_model=HistoryConversationDetailResponse,
        summary="Load one saved conversation and ordered turns for caller",
    )
    def get_my_conversation(
        conv_id: Annotated[str, Path(pattern=UUID_V4_PATTERN)],
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
        store: Annotated[ChatHistoryStore, Depends(get_history_store)],
    ) -> HistoryConversationDetailResponse:
        detail = store.get_conversation(sub=verified_profile.sub, conv_id=conv_id.lower())
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            )
        return detail

    @delete_router.delete(
        "/{conv_id}",
        response_model=HistoryDeleteResponse,
        summary="Delete one conversation owned by the signed-in caller",
    )
    def delete_my_conversation(
        conv_id: Annotated[str, Path(pattern=UUID_V4_PATTERN)],
        doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
        store: Annotated[ChatHistoryStore, Depends(get_history_store)],
    ) -> HistoryDeleteResponse:
        deleted = store.delete_conversation(sub=doctor.sub, conv_id=conv_id.lower())
        return HistoryDeleteResponse(deleted_count=deleted)

    @delete_router.delete(
        "",
        response_model=HistoryDeleteResponse,
        summary="Delete all chat history owned by the signed-in caller (DPDP erasure)",
    )
    def delete_all_my_history(
        doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
        store: Annotated[ChatHistoryStore, Depends(get_history_store)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
    ) -> HistoryDeleteResponse:
        deleted = store.delete_all_history(sub=doctor.sub)
        repo.record_history_deleted_audit(sub=doctor.sub, deleted_count=deleted)
        return HistoryDeleteResponse(deleted_count=deleted)

    router.include_router(read_router)
    router.include_router(delete_router)
    return router
