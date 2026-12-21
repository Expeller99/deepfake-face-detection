# Точка входа: собирает приложение из маршрутов. Запуск: uvicorn service.main:app
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from service.logic.predictor import Predictor
from service.routes import auth, forward, history, info


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Модели загружаю один раз при запуске, а не на каждый запрос."""
    app.state.predictor = Predictor()
    yield


app = FastAPI(
    title="Детекция дипфейков на фото лиц",
    version="1.0.0",
    description="Отправьте фото в `POST /forward` и получите ответ по каждому лицу. "
                "Токен нужен только для очистки истории: кнопка **Authorize**.",
    lifespan=lifespan,
)
for module in (info, forward, history, auth):
    app.include_router(module.router)
