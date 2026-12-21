# Подключение к базе.
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from service.config import get_settings


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    # pool_pre_ping проверяет соединение перед запросом: база могла перезапуститься
    engine = create_engine(get_settings().database_url, pool_pre_ping=True)
    return sessionmaker(engine)


def get_db() -> Iterator[Session]:
    """Сессия на один запрос. Маршрут получает её через Depends, после ответа она закрывается."""
    with get_session_factory()() as session:
        yield session
