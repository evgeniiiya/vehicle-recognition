from io import BytesIO

from PIL import Image, UnidentifiedImageError
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.body_types import body_type_code, body_type_name
from app.db import Prediction
from app.model_runtime import BodyTypeModel
from app.schemas import HistoryResponse, PredictionRecord

MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


class InvalidImage(ValueError):
    pass


def predict_and_save(contents: bytes, model: BodyTypeModel, db: Session) -> str:
    if not contents or len(contents) > MAX_UPLOAD:
        raise InvalidImage("Загрузите изображение размером до 10 МиБ")
    try:
        with Image.open(BytesIO(contents), formats=["JPEG", "PNG", "WEBP"]) as img:
            if img.width * img.height > MAX_PIXELS or getattr(img, "is_animated", False):
                raise InvalidImage("Нужен один кадр размером до 20 мегапикселей")
            if max(img.size) > min(img.size) * 10:
                raise InvalidImage("Слишком вытянутое изображение: максимум 10:1")
        body_type = model.predict(BytesIO(contents))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Файл не является читаемым JPEG, PNG или WebP") from exc
    db.add(Prediction(body_type=body_type, model=model.name))
    db.commit()
    return body_type


def read_history(db: Session, body_type: str | None, limit: int, offset: int) -> HistoryResponse:
    rows = select(Prediction)
    count = select(func.count()).select_from(Prediction)
    if body_type is not None:
        expected = Prediction.body_type == body_type_code(body_type)
        rows, count = rows.where(expected), count.where(expected)
    items = db.scalars(rows.order_by(Prediction.id.desc()).limit(limit).offset(offset))
    return HistoryResponse(
        items=[
            PredictionRecord(
                id=item.id, created_at=item.created_at, model=item.model,
                body_type=body_type_name(item.body_type), body_type_code=item.body_type,
            )
            for item in items
        ],
        total=db.scalar(count) or 0, limit=limit, offset=offset,
    )


def delete_history(db: Session) -> int:
    result = db.execute(delete(Prediction))
    db.commit()
    return result.rowcount
