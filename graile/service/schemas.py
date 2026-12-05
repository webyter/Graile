"""Request bodies for the local API.

Plain ``BaseModel`` classes with constrained scalars only, so the same file
works with either pydantic major version FastAPI happened to bring. Limits are
enforced in one place (here) rather than repeated in every endpoint.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=512)


class PasswordChange(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=512)
    new_password: str = Field(..., min_length=10, max_length=512)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=16000)
    conversation_id: int | None = None
    max_new_tokens: int = Field(120, ge=1, le=2000)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=0, le=2000)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    use_context: bool = True
    run: str | None = None


class ConversationCreate(BaseModel):
    title: str = Field("", max_length=120)


class ConversationRename(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class ResponseRating(BaseModel):
    conversation_id: int = Field(..., ge=1)
    assistant_message_id: int = Field(..., ge=1)
    rating: Literal[-1, 1]


class MemoryCreate(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    kind: str = Field("note", max_length=32)
    importance: float = Field(0.5, ge=0.0, le=1.0)
    source: str = Field("", max_length=256)


class ControlRequest(BaseModel):
    # The pattern is checked in the endpoint: pydantic v1 ignores `pattern`,
    # and this file has to work with either major version.
    action: str = Field(..., min_length=4, max_length=8)


class IngestRequest(BaseModel):
    paths: list[str] = Field(..., min_length=1, max_length=64)


class BackupRequest(BaseModel):
    name: str | None = Field(None, max_length=120)
