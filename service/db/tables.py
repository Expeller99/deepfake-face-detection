# Таблицы базы. Само фото и имя файла не храню: лицо это персональные данные.
from datetime import UTC, datetime

from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class PhotoRequest(Base):
    """Одна строка это одно проверенное фото."""
    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    model: Mapped[str] = mapped_column(String(50), index=True)
    threshold: Mapped[float]
    faces_found: Mapped[int]                                    # сколько лиц нашёл детектор
    reason: Mapped[str | None] = mapped_column(String(30))      # причина отказа, если лиц на фото нет
    time_ms: Mapped[int]

    faces: Mapped[list["FaceResult"]] = relationship(order_by="FaceResult.id")


class FaceResult(Base):
    """Одна строка это одно лицо на фото. Лиц бывает несколько, поэтому таблица отдельная."""
    __tablename__ = "faces"

    id: Mapped[int] = mapped_column(primary_key=True)
    # ondelete="CASCADE": база сама удаляет лица вместе с их фото
    request_id: Mapped[int] = mapped_column(ForeignKey("requests.id", ondelete="CASCADE"), index=True)
    size_px: Mapped[int]                                        # большая сторона рамки лица
    state: Mapped[str] = mapped_column(String(30), index=True)
    score: Mapped[float | None]
    reason: Mapped[str | None] = mapped_column(String(30))
