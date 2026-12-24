from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.body_types import body_type_name
from app.db import probe
from app.schemas import (
    Credentials, DeleteResponse, ErrorResponse, ForwardResponse, HealthResponse,
    HistoryResponse, InfoResponse, TokenResponse,
)
from app.security import issue_token, require_admin
from app.services import MAX_UPLOAD, InvalidImage, delete_history, predict_and_save, read_history

router = APIRouter()


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.sessions() as session:
        yield session


Db = Annotated[Session, Depends(get_db)]


@router.get("/info", tags=["Сервис"], summary="Назначение и классы модели")
def info(request: Request) -> InfoResponse:
    return InfoResponse(
        purpose="Классификация автомобилей по типу кузова по одной фотографии",
        model=request.app.state.model.name,
        classes=[body_type_name(code) for code in request.app.state.model.classes],
        class_codes=request.app.state.model.classes,
    )


@router.get("/health", tags=["Сервис"], summary="Проверить готовность сервиса", responses={503: {"model": ErrorResponse}})
def health(db: Db) -> HealthResponse:
    try:
        probe(db)
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных пока не готова") from exc
    return HealthResponse()


@router.post(
    "/forward", tags=["Предсказания"], summary="Определить кузов по фотографии",
    responses={400: {"model": ErrorResponse}},
)
def forward(
    request: Request, db: Db,
    image: Annotated[UploadFile, File(description="JPEG, PNG или WebP, до 10 МиБ")],
) -> ForwardResponse:
    try:
        if image.size is not None and image.size > MAX_UPLOAD:
            raise InvalidImage("Загрузите изображение размером до 10 МиБ")
        body_type = predict_and_save(
            image.file.read(MAX_UPLOAD + 1), request.app.state.model, db
        )
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc
    return ForwardResponse(body_type=body_type_name(body_type), body_type_code=body_type)


@router.get("/history", tags=["Предсказания"], summary="История с фильтром и пагинацией")
def history(
    db: Db,
    body_type: Annotated[str | None, Query(min_length=1, max_length=64, description="Название кузова на русском или код класса")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HistoryResponse:
    return read_history(db, body_type, limit, offset)


@router.post("/auth/token", tags=["Авторизация"], summary="Получить JWT", responses={401: {"model": ErrorResponse}})
def token(credentials: Credentials, request: Request) -> TokenResponse:
    return TokenResponse(access_token=issue_token(credentials, request.app.state.settings))


@router.delete(
    "/history", tags=["Предсказания"], summary="Удалить историю (требуется JWT)",
    dependencies=[Depends(require_admin)],
    responses={401: {"model": ErrorResponse}, 403: {"model": ErrorResponse}},
)
def clear_history(db: Db) -> DeleteResponse:
    return DeleteResponse(deleted=delete_history(db))
