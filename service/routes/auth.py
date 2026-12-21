from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from service.dependencies import AppSettings
from service.logic.auth import create_token, password_ok
from service.schemas import ErrorResponse, TokenResponse

router = APIRouter(prefix="/auth", tags=["Вход"])


@router.post("/token", summary="Получить токен", responses={401: {"model": ErrorResponse}})
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], settings: AppSettings) -> TokenResponse:
    """Имя и пароль задаются в `.env`. Токен нужен только для `DELETE /history`.
    В `/docs` удобнее нажать кнопку **Authorize**: она вызовет этот маршрут сама."""
    if not password_ok(form.username, form.password, settings):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Неверное имя или пароль",
                            headers={"WWW-Authenticate": "Bearer"})
    return TokenResponse(access_token=create_token(settings))
