# Общая подготовка тестов. Docker и PostgreSQL не нужны: база это временный файл SQLite.
# Таблицы создаёт настоящая миграция, поэтому заодно проверяется и она.
import io

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from service.config import Settings, get_settings
from service.db.session import get_db
from service.main import app

SETTINGS = Settings(_env_file=None, postgres_user="test", postgres_password="test", postgres_db="test",
                    secret_key="only-for-tests-" * 3, admin_username="admin", admin_password="test-password")


@pytest.fixture
def client(tmp_path):
    url = f"sqlite:///{tmp_path}/test.db"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")

    engine = create_engine(url)
    # SQLite по умолчанию не следит за связями таблиц, включаю, чтобы удаление работало как в PostgreSQL
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"))

    def test_db():
        with sessionmaker(engine)() as session:
            yield session

    # Подменяю зависимости: вместо PostgreSQL временная база, вместо .env тестовые настройки
    app.dependency_overrides[get_db] = test_db
    app.dependency_overrides[get_settings] = lambda: SETTINGS
    with TestClient(app) as test_client:        # with запускает lifespan, то есть загрузку моделей
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.fixture
def token(client):
    answer = client.post("/auth/token", data={"username": "admin", "password": "test-password"})
    return {"Authorization": f"Bearer {answer.json()['access_token']}"}


def picture(mode="RGB", size=(400, 300), format="PNG", **save) -> bytes:
    """Картинка без лица: плавный переход серого."""
    gray = Image.fromarray(np.tile(np.linspace(60, 200, size[0], dtype=np.uint8), (size[1], 1)))
    file = io.BytesIO()
    gray.convert(mode).save(file, format, **save)
    return file.getvalue()


def make_face(x=100, y=80, side=120, nose_shift=0.0) -> dict:
    """Рамка и пять точек лица, как их отдаёт детектор. nose_shift поворачивает голову."""
    points = np.array([[.3, .4], [.7, .4], [.5 + .4 * nose_shift, .6], [.35, .8], [.65, .8]]) * side + [x, y]
    return {"box": np.array([x, y, side, side], float), "points": points, "det_score": 0.9}


@pytest.fixture
def faces(monkeypatch):
    """Фото людей в открытый репозиторий не кладу, поэтому говорю детектору, где «лица» на картинке.
    Нарезка, модель и порог при этом настоящие."""
    def set_faces(*items):
        monkeypatch.setattr("prep.detect_faces", lambda rgb: [dict(item) for item in items])

    return set_faces
