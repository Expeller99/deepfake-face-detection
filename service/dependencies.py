# Общие зависимости. FastAPI вызывает их до маршрута и передаёт ему готовый результат (Depends).
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from service.config import Settings, get_settings
from service.db.session import get_db
from service.logic.auth import read_token
from service.logic.predictor import Predictor

# Достаёт токен из заголовка Authorization: Bearer ... Без токена сразу отвечает 401.
# Благодаря tokenUrl в /docs появляется кнопка Authorize.
bearer = OAuth2PasswordBearer(tokenUrl="auth/token")


def get_predictor(request: Request) -> Predictor:
    """Модели загружены при запуске и лежат в app.state."""
    return request.app.state.predictor


def get_current_user(token: Annotated[str, Depends(bearer)],
                     settings: Annotated[Settings, Depends(get_settings)]) -> str:
    username = read_token(token, settings)
    if username is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Токен неверный или просрочен",
                            headers={"WWW-Authenticate": "Bearer"})
    return username


# Короткие имена, чтобы не повторять Depends в каждом маршруте
DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]
Models = Annotated[Predictor, Depends(get_predictor)]
CurrentUser = Annotated[str, Depends(get_current_user)]
