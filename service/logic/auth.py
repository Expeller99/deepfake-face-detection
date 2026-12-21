# Вход: проверка пароля, выдача и чтение JWT.
from datetime import UTC, datetime, timedelta
from secrets import compare_digest

import jwt

from service.config import Settings

ALGORITHM = "HS256"


def password_ok(username: str, password: str, settings: Settings) -> bool:
    # compare_digest тратит одинаковое время на любую строку: по времени ответа пароль не угадать
    name_ok = compare_digest(username.encode(), settings.admin_username.encode())
    pass_ok = compare_digest(password.encode(), settings.admin_password.encode())
    return name_ok and pass_ok


def create_token(settings: Settings) -> str:
    """Токен: кто вошёл (sub) и до какого времени пропуск действует (exp). Подписан секретным ключом."""
    expires = datetime.now(UTC) + timedelta(minutes=settings.token_minutes)
    return jwt.encode({"sub": settings.admin_username, "exp": expires}, settings.secret_key, algorithm=ALGORITHM)


def read_token(token: str, settings: Settings) -> str | None:
    """Имя пользователя или None, если токен просрочен, подделан или чужой."""
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[ALGORITHM],
                             options={"require": ["sub", "exp"]})
    except jwt.InvalidTokenError:
        return None
    return payload["sub"] if payload["sub"] == settings.admin_username else None
