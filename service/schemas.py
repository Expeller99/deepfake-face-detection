# Форматы запросов и ответов (Pydantic). По ним FastAPI проверяет данные и строит /docs.
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class State(StrEnum):
    detected = "detected"                       # обнаружены признаки подделки
    not_detected = "not_detected"               # признаки не обнаружены
    insufficient_data = "insufficient_data"     # недостаточно данных, сервис отвечать отказался


class Reason(StrEnum):
    face_not_found = "face_not_found"
    face_too_small = "face_too_small"
    profile = "profile"


class WarningCode(StrEnum):
    generated_faces_not_covered = "generated_faces_not_covered"
    large_face = "large_face"


class ErrorResponse(BaseModel):
    detail: str = Field(description="Что пошло не так")


# --- модели ---

class Quality(BaseModel):
    eval_set: str = Field(description="На каких данных измерено")
    auc: float = Field(description="Общее качество: 0,5 это монетка, 1 это идеально")
    caught_fakes: float = Field(description="Доля пойманных подделок при пороге сервиса (TPR)")
    false_alarms: float = Field(description="Доля настоящих лиц, обвинённых зря (FPR)")


class ModelCard(BaseModel):
    """Описание модели из файла models/registry/*.json."""
    name: str = Field(examples=["resnet18-aug"])
    version: str
    is_default: bool = Field(description="Берётся, если в запросе модель не названа")
    description: str
    trained_on: str
    quality: list[Quality]
    limitations: list[str]


class ModelInfo(ModelCard):
    threshold: float = Field(description="Порог в шкале от 0 до 1. Балл не ниже порога означает признаки подделки")


# --- /info и /health ---

class InfoResponse(BaseModel):
    name: str
    purpose: str
    how_it_works: str
    dataset: str
    default_model: str
    models: list[str]
    limitations: list[str]


class HealthResponse(BaseModel):
    status: str = Field(description="ok или unavailable")
    database: bool = Field(description="База отвечает")
    models_loaded: list[str]


# --- /auth/token ---

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


# --- /forward ---

class FaceAnswer(BaseModel):
    box: tuple[int, int, int, int] = Field(description="Рамка лица в пикселях фото: x, y, ширина, высота")
    state: State
    score: float | None = Field(description="Балл модели от 0 до 1. Это не вероятность подделки")
    reason: Reason | None = Field(description="Почему сервис отказался отвечать")
    warnings: list[WarningCode]


class ForwardResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "id": 1, "model": "resnet18-aug", "threshold": 0.878, "faces_found": 2, "reason": None,
        "faces": [
            {"box": [412, 180, 96, 121], "state": "not_detected", "score": 0.12, "reason": None,
             "warnings": ["generated_faces_not_covered"]},
            {"box": [655, 201, 28, 34], "state": "insufficient_data", "score": None, "reason": "face_too_small",
             "warnings": []}],
        "time_ms": 85}})

    id: int = Field(description="Номер записи в истории")
    model: str
    threshold: float
    faces_found: int = Field(description="Сколько лиц найдено. В ответе не больше пяти, самые крупные")
    reason: Reason | None = Field(description="face_not_found, если лиц на фото нет")
    faces: list[FaceAnswer]
    time_ms: int


# --- /history ---

class HistoryFace(BaseModel):
    model_config = ConfigDict(from_attributes=True)     # собирается прямо из строки таблицы

    size_px: int = Field(description="Большая сторона рамки лица")
    state: State
    score: float | None
    reason: Reason | None


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    model: str
    threshold: float
    faces_found: int
    reason: Reason | None
    time_ms: int
    faces: list[HistoryFace]


class HistoryResponse(BaseModel):
    total: int = Field(description="Сколько записей подходит под фильтры")
    limit: int
    offset: int
    items: list[HistoryItem]


class DeleteResponse(BaseModel):
    deleted: int = Field(description="Сколько фото удалено из истории")
