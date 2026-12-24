# Alembic запускает этот файл при каждой команде: подключается к базе и выполняет миграции.
from alembic import context
from sqlalchemy import create_engine

from service.config import get_settings
from service.db.tables import Base

# Тесты подставляют свой адрес, в обычном запуске он берётся из настроек
url = context.config.get_main_option("sqlalchemy.url") or get_settings().database_url

with create_engine(url).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
