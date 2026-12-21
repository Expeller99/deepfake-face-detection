# Работа с базой: записать ответ, показать историю, удалить её.
from sqlalchemy import Select, delete, func, or_, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from service.db.tables import FaceResult, PhotoRequest
from service.logic.predictor import Prediction
from service.schemas import State


def database_ok(db: Session) -> bool:
    """Отвечает ли база. Самый простой запрос: SELECT 1."""
    try:
        db.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False


def save(db: Session, prediction: Prediction, time_ms: int) -> int:
    """Записывает ответ (без фото) и возвращает номер записи."""
    row = PhotoRequest(
        model=prediction.model, threshold=prediction.threshold, faces_found=prediction.faces_found,
        reason=prediction.reason, time_ms=time_ms,
        faces=[FaceResult(size_px=max(f.box[2], f.box[3]), state=f.state, score=f.score, reason=f.reason)
               for f in prediction.faces])
    db.add(row)
    db.commit()
    return row.id


def add_filters(query: Select, model: str | None, state: State | None) -> Select:
    if model is not None:
        query = query.where(PhotoRequest.model == model)
    if state is not None:
        has_face = PhotoRequest.faces.any(FaceResult.state == state)
        # Фото совсем без лиц это тоже «недостаточно данных», хотя строк в таблице faces у него нет
        if state == State.insufficient_data:
            has_face = or_(has_face, PhotoRequest.reason.is_not(None))
        query = query.where(has_face)
    return query


def find(db: Session, model: str | None, state: State | None, limit: int, offset: int) -> tuple[int, list[PhotoRequest]]:
    """Страница истории, новые записи сверху, и сколько всего записей подходит под фильтры."""
    total = db.scalar(add_filters(select(func.count(PhotoRequest.id)), model, state)) or 0
    # selectinload забирает лица всех фото страницы одним запросом, а не отдельным на каждое фото
    page = (add_filters(select(PhotoRequest), model, state).options(selectinload(PhotoRequest.faces))
            .order_by(PhotoRequest.id.desc()).limit(limit).offset(offset))
    return total, list(db.scalars(page))


def clear(db: Session) -> int:
    """Удаляет всю историю. Лица удаляет сама база (ondelete="CASCADE" в таблице faces)."""
    deleted = db.execute(delete(PhotoRequest)).rowcount
    db.commit()
    return deleted
