# Модели и ответ по каждому лицу. Нарезка лица и балл берутся из src/, того же кода, на котором
# модели учились: иначе числа в отчёте и ответы сервиса разошлись бы.
import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from service.schemas import FaceAnswer, ModelCard, ModelInfo, Reason, State, WarningCode
from src.pipeline import VIEW, load_model, photo_to_faces, score_faces

REGISTRY = Path(__file__).resolve().parents[2] / "models" / "registry"

MAX_FACES = 5           # отвечаю по пяти самым крупным лицам
MIN_FACE = 64           # меньше 64 px: таких лиц в проверочных данных мало, качество не измерить
PROFILE_LIMIT = 0.8     # граница профиля, подобрана в src/cp4_checks.py
LARGE_CROP = 256        # на лицах крупнее модель чаще обвиняет зря


def to_scale(logit: float) -> float:
    """Выход сети может быть любым числом. Сигмоида переводит его в шкалу от 0 до 1.
    Порог перевожу этой же формулой, поэтому решение не меняется."""
    return 1 / (1 + math.exp(-logit))


def profile_ratio(points: np.ndarray) -> float:
    """Насколько нос смещён от середины между глазами, в долях расстояния между глазами.
    0 значит «смотрит прямо», чем больше, тем сильнее повёрнута голова."""
    eye_1, eye_2, nose = points[0], points[1], points[2]
    distance = math.hypot(*(eye_2 - eye_1))
    return abs(nose[0] - (eye_1[0] + eye_2[0]) / 2) / max(distance, 1e-6)


def refuse_reason(box: np.ndarray, points: np.ndarray) -> Reason | None:
    """Причина отказа или None, если лицо годится для проверки."""
    if max(box[2], box[3]) < MIN_FACE:
        return Reason.face_too_small
    if profile_ratio(points) > PROFILE_LIMIT:
        return Reason.profile
    return None


@dataclass
class Prediction:
    model: str
    threshold: float
    faces_found: int
    reason: Reason | None
    faces: list[FaceAnswer]


class Predictor:
    """Держит обе модели в памяти. Создаётся один раз при запуске сервиса."""

    def __init__(self) -> None:
        self.cards: dict[str, ModelInfo] = {}
        self.networks: dict[str, dict] = {}
        # Детектор лиц один на всех и запоминает размер кадра, а FastAPI обрабатывает запросы
        # в нескольких потоках. Замок пускает к модели по одному фото.
        self.lock = Lock()
        for path in sorted(REGISTRY.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            card = ModelCard.model_validate(raw)
            network = load_model(raw["variant"])
            self.networks[card.name] = network
            self.cards[card.name] = ModelInfo(**card.model_dump(), threshold=to_scale(network["threshold"]))
        self.default = next(card.name for card in self.cards.values() if card.is_default)

    def predict(self, rgb: np.ndarray, model: str) -> Prediction:
        threshold = self.cards[model].threshold
        with self.lock:
            found = photo_to_faces(rgb)
            largest = sorted(found, key=lambda f: f["box"][2] * f["box"][3], reverse=True)[:MAX_FACES]
            reasons = [refuse_reason(f["box"], f["points"]) for f in largest]
            good = [f["crop"] for f, reason in zip(largest, reasons) if reason is None]
            scores = iter(score_faces(good, self.networks[model]))

        answers = []
        for face, reason in zip(largest, reasons):
            score, state, warnings = None, State.insufficient_data, []
            if reason is None:
                score = to_scale(float(next(scores)))
                state = State.detected if score >= threshold else State.not_detected
                if state == State.not_detected:
                    warnings.append(WarningCode.generated_faces_not_covered)
                if VIEW / face["zoom"] >= LARGE_CROP:       # сторона кропа в пикселях исходного фото
                    warnings.append(WarningCode.large_face)
            x, y, w, h = (round(float(v)) for v in face["box"])
            answers.append(FaceAnswer(box=(x, y, w, h), state=state, score=score, reason=reason, warnings=warnings))
        return Prediction(model, threshold, len(found), None if found else Reason.face_not_found, answers)
