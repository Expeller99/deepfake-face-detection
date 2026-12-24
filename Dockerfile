FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Обычный пользователь без прав администратора: от его имени работает сервис
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app

WORKDIR /srv

# PyTorch беру в сборке для процессора: она в разы легче, видеокарты в контейнере всё равно нет
RUN python3 -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu

# Библиотеки ставлю раньше кода: пока список не менялся, Docker берёт этот слой из кэша
COPY requirements-service.txt ./
RUN python3 -m pip install -r requirements-service.txt

COPY alembic.ini ./
COPY migrations/ ./migrations/
COPY models/ ./models/
COPY src/ ./src/
COPY service/ ./service/

USER 10001:10001
EXPOSE 8000

# Сначала миграции создают таблицы, потом запускается сервис
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn service.main:app --host 0.0.0.0 --port 8000"]
