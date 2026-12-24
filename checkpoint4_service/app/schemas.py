from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, SecretStr


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: SecretStr = Field(min_length=1, max_length=512)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class ErrorResponse(BaseModel):
    detail: str


class InfoResponse(BaseModel):
    purpose: str
    model: str
    classes: list[str]
    class_codes: list[str]
    runtime: Literal["CPU"] = "CPU"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ForwardResponse(BaseModel):
    body_type: str = Field(description="Название кузова на русском языке")
    body_type_code: str = Field(description="Код класса обученной модели")


class PredictionRecord(ForwardResponse):
    model: str
    id: int
    created_at: datetime


class HistoryResponse(BaseModel):
    items: list[PredictionRecord]
    total: int
    limit: int
    offset: int


class DeleteResponse(BaseModel):
    deleted: int
