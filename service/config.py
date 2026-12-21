# Настройки сервиса. Все значения приходят из переменных окружения (или из файла .env), в коде секретов нет.
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_user: str
    postgres_password: str
    postgres_db: str
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    secret_key: str = Field(min_length=32)      # этим ключом подписываю токены
    token_minutes: int = 60                     # сколько живёт токен
    admin_username: str
    admin_password: str

    @property
    def database_url(self) -> str:
        # URL.create сам экранирует спецсимволы в пароле
        url = URL.create("postgresql+psycopg", self.postgres_user, self.postgres_password,
                         self.postgres_host, self.postgres_port, self.postgres_db)
        return url.render_as_string(hide_password=False)


@lru_cache
def get_settings() -> Settings:
    """Читаю настройки один раз и дальше отдаю готовые."""
    return Settings()
