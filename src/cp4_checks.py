# Чекпойнт 4: проверки сервиса на настоящих данных (датасета в git нет, поэтому это не тесты, а отдельный скрипт).
#
#   profile  где провести границу «профиль», на лицах Train                results/cp4/profile_limit.csv
#   scores   балл сервиса против того же кода вне сервиса на 20 фото Val,  results/cp4/service_scores.csv
#            на процессоре и на видеокарте. Сервис должен быть запущен
#   calib    доля ложных тревог на калибровочных лицах на процессоре       results/cp4/threshold_cpu.csv
#   compress что будет, если сжать целое фото, как мессенджер, а не готовый кроп    results/cp4/compressed_photos.csv
#
# Запуск: .venv/bin/python src/cp4_checks.py profile | scores [http://127.0.0.1:8000] | calib | compress
import json
import sys
import urllib.request
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import ROOT, load_model, photo_to_faces, read_rgb, score_faces, score_photo

OUT = ROOT / "results" / "cp4"
IMAGES = ROOT / "data" / "openforensics" / "images"
CP3 = ROOT / "results" / "cache" / "cp3"
MODELS = {"resnet18-aug": "all", "resnet18-base": "flip"}


def profile():
    """Профиль это поворот больше 45 градусов по MediaPipe. Смещение носа сервис считает по 5 точкам YuNet."""
    a = pd.read_parquet(ROOT / "results" / "attributes.parquet")
    a = a[(a["split"] == "Train") & (a["face_side_px"] >= 64) & a["abs_yaw"].notna() & a["yn_yaw_proxy"].notna()]
    shift, is_profile = a["yn_yaw_proxy"].abs(), a["abs_yaw"] > 45
    rows = [{"limit": c, "profiles_refused": (shift[is_profile] > c).mean(),
             "normal_refused": (shift[~is_profile] > c).mean(),
             "n_profiles": int(is_profile.sum()), "n_normal": int((~is_profile).sum())}
            for c in np.round(np.arange(0.4, 1.25, 0.1), 1)]
    save(pd.DataFrame(rows), "profile_limit")


def ask_service(url, path, model):
    """POST /forward с файлом, как это делает curl."""
    edge = uuid.uuid4().hex
    body = (f'--{edge}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
            f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="photo"\r\n\r\n').encode()
    body += path.read_bytes() + f"\r\n--{edge}--\r\n".encode()
    request = urllib.request.Request(f"{url}/forward", body, {"Content-Type": f"multipart/form-data; boundary={edge}"})
    return json.load(urllib.request.urlopen(request))


def scores(url="http://127.0.0.1:8000"):
    photos = sorted(p for p in (IMAGES / "Val").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    photos = np.random.default_rng(42).choice(photos, 20, replace=False)
    rows = []
    for name, variant in MODELS.items():
        cpu, gpu = load_model(variant), load_model(variant, "mps")
        for path in photos:
            here = {tuple(f["box"]): f["logit"] for f in score_photo(read_rgb(path), cpu)}
            card = {tuple(f["box"]): f["logit"] for f in score_photo(read_rgb(path), gpu)}
            for face in ask_service(url, path, name)["faces"]:
                if face["score"] is not None:
                    box = tuple(face["box"])
                    rows.append({"photo": path.name, "model": name, "service": face["score"],
                                 "cpu": 1 / (1 + np.exp(-here[box])), "mps": 1 / (1 + np.exp(-card[box]))})
    df = pd.DataFrame(rows)
    df["diff_cpu"], df["diff_mps"] = (df["service"] - df["cpu"]).abs(), (df["service"] - df["mps"]).abs()
    save(df, "service_scores")
    print(df.groupby("model")[["diff_cpu", "diff_mps"]].max())


def calib():
    """Порог выбран по баллам с видеокарты. Проверяю, что на процессоре он даёт тот же 1% ложных тревог."""
    index = pd.read_parquet(CP3 / "index.parquet")
    real = index.index[(index["part"] == "calib") & (index["y_fake"] == 0) & index["align_ok"]].to_numpy()
    crops = np.load(CP3 / "crops_align.npy", mmap_mode="r")
    rows = []
    for name, variant in MODELS.items():
        model = load_model(variant)
        s = np.concatenate([score_faces(crops[real[i:i + 128]], model) for i in range(0, len(real), 128)])
        rows.append({"model": name, "n_real": len(real), "false_alarms_cpu": (s >= model["threshold"]).mean()})
    save(pd.DataFrame(rows), "threshold_cpu")


def iou(a, b):
    """Насколько совпали две рамки x, y, w, h: 1 полностью, 0 не пересеклись."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / (a[2] * a[3] + b[2] * b[3] - both)


def compress_batch(photos):
    """Для каждого фото: ищем лица заново на исходном кадре и на сжатом в JPEG 50, считаем балл обеими моделями."""
    import torch
    torch.set_num_threads(1)
    models = {name: load_model(variant) for name, variant in MODELS.items()}
    rows = []
    for file, faces in photos:
        rgb = read_rgb(IMAGES / "Val" / file)
        small = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 50])[1]
        versions = {"as_is": rgb, "photo_jpeg50": cv2.imdecode(small, cv2.IMREAD_COLOR)[:, :, ::-1]}
        for version, image in versions.items():
            found = photo_to_faces(image)
            for y_fake, *box in faces:
                best = max(found, key=lambda f: iou(box, f["box"]), default=None)
                ok = best is not None and iou(box, best["box"]) >= 0.5
                for name, model in models.items():
                    fake = bool(score_faces([best["crop"]], model)[0] >= model["threshold"]) if ok else None
                    rows.append({"model": name, "version": version, "y_fake": y_fake, "found": ok, "fake": fake})
    return rows


def compress(n=1500):
    index = pd.read_parquet(CP3 / "index.parquet")
    val = index[(index["part"] == "val") & index["align_ok"]]
    columns = ["y_fake", "det_x", "det_y", "det_w", "det_h"]
    photos = [(file, g[columns].to_numpy(float).tolist()) for file, g in val.groupby("file")]
    pick = np.random.default_rng(42).choice(len(photos), int(n), replace=False)
    with ProcessPoolExecutor(8) as pool:
        parts = pool.map(compress_batch, [[photos[i] for i in part] for part in np.array_split(pick, 24)])
        df = pd.DataFrame([row for part in parts for row in part])
    out = []
    for (model, version), g in df.groupby(["model", "version"]):
        real, fake = g[g["y_fake"] == 0], g[g["y_fake"] == 1]
        out.append({"model": model, "version": version, "n_real": len(real), "n_fake": len(fake),
                    "faces_lost": 1 - g["found"].mean(),
                    "caught_fakes": fake["fake"].dropna().astype(bool).mean(),
                    "false_alarms": real["fake"].dropna().astype(bool).mean()})
    save(pd.DataFrame(out), "compressed_photos")


def save(df, name):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    {"profile": profile, "scores": scores, "calib": calib, "compress": compress}[sys.argv[1]](*sys.argv[2:])
