# Тесты маршрутов: обычная работа и ошибки.
import csv
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from conftest import SETTINGS, make_face, picture
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from service.db.session import get_db


def send(client, data=None, name="photo.png", **form):
    return client.post("/forward", files={"file": (name, data or picture())}, data=form)


# --- о сервисе ---

def test_info(client):
    answer = client.get("/info")
    assert answer.status_code == 200
    body = answer.json()
    assert body["default_model"] == "resnet18-aug"
    assert set(body["models"]) == {"resnet18-aug", "resnet18-base"}
    assert body["purpose"] and body["limitations"]


def test_health(client):
    answer = client.get("/health")
    assert answer.status_code == 200
    assert answer.json() == {"status": "ok", "database": True, "models_loaded": ["resnet18-aug", "resnet18-base"]}


def test_health_without_database_is_503(client):
    broken = sessionmaker(create_engine("sqlite:////no/such/folder/test.db"))
    client.app.dependency_overrides[get_db] = lambda: broken()
    answer = client.get("/health")
    assert answer.status_code == 503 and answer.json()["database"] is False


def test_models_quality_matches_results(client):
    """Числа в GET /models те же, что в таблице опытов чекпойнта 3."""
    with open("results/cp3/runs.csv") as file:
        runs = {(r["exp"], r["aug"], r["eval_set"]): r for r in csv.DictReader(file)
                if r["model"] == "resnet18" and r["seed"] == "42" and r["degrade"] == "clean" and r["crop"] == "align"}
    cards = {card["name"]: card for card in client.get("/models").json()}
    for name, key in {"resnet18-aug": ("aug", "all"), "resnet18-base": ("base", "flip")}.items():
        for quality, part in zip(cards[name]["quality"], ("val", "test")):
            run = runs[(*key, part)]
            assert quality["auc"] == pytest.approx(float(run["auc"]), abs=0.001)
            assert quality["caught_fakes"] == pytest.approx(float(run["tpr_calib"]), abs=0.001)
            assert quality["false_alarms"] == pytest.approx(float(run["fpr_calib"]), abs=0.001)
        assert 0 < cards[name]["threshold"] < 1


# --- проверка фото: основной сценарий ---

def test_forward_saves_answer_to_history(client, faces):
    faces(make_face())
    answer = send(client)
    assert answer.status_code == 200
    body = answer.json()
    face = body["faces"][0]
    assert body["model"] == "resnet18-aug" and body["faces_found"] == 1
    assert face["box"] == [100, 80, 120, 120]
    assert face["state"] == ("detected" if face["score"] >= body["threshold"] else "not_detected")

    history = client.get("/history").json()
    assert history["total"] == 1
    assert history["items"][0]["id"] == body["id"]
    assert history["items"][0]["faces"][0]["score"] == pytest.approx(face["score"])


def test_photo_without_face(client):
    """Здесь детектор настоящий. Нет лица это не ошибка: код 200 и причина."""
    body = send(client).json()
    assert body["reason"] == "face_not_found" and body["faces"] == []


def test_small_face_and_profile_are_refused(client, faces):
    faces(make_face(side=60), make_face(x=200, nose_shift=1.0))
    reasons = {face["reason"]: face for face in send(client).json()["faces"]}
    assert set(reasons) == {"face_too_small", "profile"}
    assert all(face["state"] == "insufficient_data" and face["score"] is None for face in reasons.values())


def test_large_face_gets_warning(client, faces):
    faces(make_face(x=20, y=10, side=280))
    assert "large_face" in send(client).json()["faces"][0]["warnings"]


def test_only_five_largest_faces(client, faces):
    faces(*[make_face(side=70 + i) for i in range(7)])
    body = send(client).json()
    assert body["faces_found"] == 7
    assert [face["box"][2] for face in body["faces"]] == [76, 75, 74, 73, 72]


# --- проверка фото: ошибки ---

def test_no_file_is_422(client):
    assert client.post("/forward").status_code == 422


def test_unknown_model_is_404(client):
    assert send(client, model="no-such-model").status_code == 404


@pytest.mark.parametrize("data", [
    b"this is not a picture",
    b"\0\0\0\x18ftypheic" + b"\0" * 100,             # HEIC с iPhone
    picture()[:300],                                    # файл обрезан
    picture("1", size=(10_000, 5_001)),                 # больше 50 млн пикселей, а весит несколько килобайт
    b"\xff" * (10 * 1024 * 1024 + 1),                 # больше 10 МБ
], ids=["text", "heic", "broken", "too_many_pixels", "too_big"])
def test_bad_file_is_400(client, data):
    answer = send(client, data)
    assert answer.status_code == 400
    assert answer.json()["detail"]
    assert client.get("/history").json()["total"] == 0


# --- история ---

def test_history_filters_and_pages(client, faces):
    faces(make_face())
    for _ in range(3):
        send(client, model="resnet18-base")
    faces()                                             # на этом фото лиц нет
    send(client)

    def ids(**params):
        return [item["id"] for item in client.get("/history", params=params).json()["items"]]

    assert ids() == [4, 3, 2, 1]                        # новые сверху
    assert ids(limit=2, offset=1) == [3, 2]
    assert ids(model="resnet18-base") == [3, 2, 1]
    assert ids(state="insufficient_data") == [4]
    assert client.get("/history", params={"model": "resnet18-base", "limit": 1}).json()["total"] == 3


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"state": "maybe"}])
def test_bad_history_params_are_422(client, params):
    assert client.get("/history", params=params).status_code == 422


# --- вход и удаление ---

def test_wrong_password_is_401(client):
    assert client.post("/auth/token", data={"username": "admin", "password": "wrong"}).status_code == 401


def test_delete_without_token_is_401(client):
    send(client)
    assert client.delete("/history").status_code == 401
    assert client.get("/history").json()["total"] == 1      # история цела


@pytest.mark.parametrize("key, minutes", [(SETTINGS.secret_key, -1), ("another-key-" * 4, 60)],
                         ids=["expired", "forged"])
def test_bad_token_is_401(client, key, minutes):
    expires = datetime.now(UTC) + timedelta(minutes=minutes)
    bad = jwt.encode({"sub": "admin", "exp": expires}, key, algorithm="HS256")
    assert client.delete("/history", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_delete_with_token(client, token, faces):
    faces(make_face(), make_face(x=250))
    send(client)
    send(client)
    answer = client.delete("/history", headers=token)
    assert answer.status_code == 200 and answer.json() == {"deleted": 2}
    assert client.get("/history").json()["total"] == 0
