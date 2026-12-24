from typing import Annotated

from fastapi import APIRouter, Query

from service.dependencies import CurrentUser, DbSession
from service.logic import history
from service.schemas import DeleteResponse, ErrorResponse, HistoryItem, HistoryResponse, State

router = APIRouter(prefix="/history", tags=["История"])


@router.get("", summary="Прошлые ответы")
def show(
    db: DbSession,
    model: Annotated[str | None, Query(description="Только эта модель")] = None,
    state: Annotated[State | None, Query(description="Только фото, где есть лицо с таким состоянием")] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Сколько записей на странице")] = 20,
    offset: Annotated[int, Query(ge=0, description="Сколько записей пропустить")] = 0,
) -> HistoryResponse:
    """Новые записи сверху. Вторая страница по 20 записей это `limit=20&offset=20`."""
    total, rows = history.find(db, model, state, limit, offset)
    return HistoryResponse(total=total, limit=limit, offset=offset,
                           items=[HistoryItem.model_validate(row) for row in rows])


@router.delete("", summary="Очистить историю (нужен токен)", responses={401: {"model": ErrorResponse}})
def clear(db: DbSession, user: CurrentUser) -> DeleteResponse:
    """Удаляет все записи. Без токена или с просроченным токеном отвечает 401."""
    return DeleteResponse(deleted=history.clear(db))
