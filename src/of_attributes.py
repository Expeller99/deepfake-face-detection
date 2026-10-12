# Шаг 5 плана EDA: таблица атрибутов «строка = лицо» (тяжёлая часть, считается в фоне).
# Для каждого лица по пикселям считаем:
#   поза (yaw, pitch, roll)   - MediaPipe Face Landmarker на кропе x1,3;
#   прокси позы по 5 точкам   - детектор YuNet (нужен, чтобы проверить гипотезу MNAR о пропусках позы);
#   освещение                 - CIE Lab по полигон-маске лица из разметки;
#   тон кожи (ITA)            - по участкам щёк, найденным по ландмаркам MediaPipe;
#   резкость, шум, доля высоких частот - по кропу рамки 128x128 в оттенках серого.
# Геометрия (размер, доля кадра, соседи) считается прямо в ноутбуке из JSON: она не требует пикселей.
#
# Запуск: .venv/bin/python src/of_attributes.py Val Test-Dev Train
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import ROOT, CACHE, load_split, read_rgb, polygon_mask, crop_face  # noqa: E402

CROP = 256  # сторона кропа для MediaPipe и YuNet

# Индексы ландмарков MediaPipe (сетка из 478 точек) в центре щёк: левая и правая
CHEEK_LEFT, CHEEK_RIGHT = 50, 280

_landmarker = None
_yunet = None


def landmarker():
    """MediaPipe Face Landmarker создаётся один раз на процесс (это дорого)."""
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import vision, BaseOptions
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ROOT / "models" / "face_landmarker.task")),
            num_faces=2,  # 2, чтобы заметить, если в кроп попало чужое лицо
            output_facial_transformation_matrixes=True)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


def yunet():
    """YuNet: лёгкий детектор лиц OpenCV, возвращает рамку и 5 точек
    (глаза, кончик носа, уголки рта) и уверенность."""
    global _yunet
    if _yunet is None:
        _yunet = cv2.FaceDetectorYN.create(str(ROOT / "models" / "yunet.onnx"), "", (CROP, CROP), 0.5, 0.3, 50)
    return _yunet


def euler_from_matrix(m):
    """Углы Эйлера (градусы) из матрицы поворота 3x3 головы, которую возвращает MediaPipe.
    yaw: поворот влево-вправо, pitch: наклон вверх-вниз, roll: наклон к плечу."""
    r = np.asarray(m)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], sy))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


def pose_mediapipe(crop_rgb):
    """Поза по MediaPipe. Лицо считаем «своим», если центр ландмарков ближе 25% стороны
    кропа к центру кропа (наше лицо стоит в центре, чужое - у края)."""
    import mediapipe as mp
    res = landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb)))
    out = {"mp_n_faces": len(res.face_landmarks), "pose_ok": False}
    best, best_d = None, 1e9
    for k, lms in enumerate(res.face_landmarks):
        xs = np.array([p.x for p in lms])
        ys = np.array([p.y for p in lms])
        d = math.hypot(xs.mean() - 0.5, ys.mean() - 0.5)
        if d < best_d:
            best, best_d = k, d
    if best is None:
        out["pose_fail"] = "no_face"
        return out, None
    if best_d > 0.25:
        out["pose_fail"] = "off_center"  # нашли только соседнее лицо
        return out, None
    yaw, pitch, roll = euler_from_matrix(res.facial_transformation_matrixes[best])
    out.update(pose_ok=True, yaw=yaw, pitch=pitch, roll=roll, pose_fail="")
    lms = res.face_landmarks[best]
    pts = np.array([[p.x * CROP, p.y * CROP] for p in lms])
    return out, pts


def pose_yunet(crop_rgb):
    """Грубый прокси поворота по 5 точкам YuNet:
    смещение кончика носа от середины глаз по горизонтали, делённое на расстояние между глазами.
    0 = анфас, около +-0,5 и больше = сильный поворот. Это не угол, а независимая
    от MediaPipe грубая шкала: она нужна, чтобы посмотреть на лица, где MediaPipe не сработал."""
    det = yunet()
    det.setInputSize((CROP, CROP))
    _, faces = det.detect(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
    if faces is None:
        return {"yn_ok": False}
    # берём детекцию, ближайшую к центру кропа
    centers = faces[:, 0:2] + faces[:, 2:4] / 2
    k = int(np.argmin(np.hypot(centers[:, 0] - CROP / 2, centers[:, 1] - CROP / 2)))
    f = faces[k]
    eye_r, eye_l, nose = f[4:6], f[6:8], f[8:10]
    eye_mid = (eye_r + eye_l) / 2
    iod = np.hypot(*(eye_l - eye_r))  # межзрачковое расстояние
    return {"yn_ok": True, "yn_score": float(f[14]),
            "yn_yaw_proxy": float((nose[0] - eye_mid[0]) / max(iod, 1e-6))}


def lab_L_b(rgb):
    """Перевод RGB -> CIE Lab. OpenCV хранит L в 0..255, переводим в 0..100; b* центрируем в 0."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[..., 0] * 100 / 255, lab[..., 2] - 128


def ita_degrees(L, b):
    """ITA = arctan((L* - 50) / b*) * 180 / pi по средним L* и b* участка кожи
    (так считают в дерматологии и в работах о справедливости детекторов).
    Формула имеет смысл только при b* > 0 (у кожи b* почти всегда > 0, она желтоватая);
    при b* <= 0 возвращаем NaN. Диапазон результата: -90..+90 градусов."""
    L_mean, b_mean = float(np.mean(L)), float(np.mean(b))
    if b_mean <= 0:
        return np.nan
    return float(np.degrees(np.arctan((L_mean - 50) / b_mean)))


def noise_sigma(gray):
    """Оценка шума по Иммеркеру (Immerkaer, 1996): свёртка с ядром, гасящим плавные
    перепады яркости, и средний модуль отклика. Больше - шумнее."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    resp = cv2.filter2D(gray.astype(np.float64), -1, k)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2) * np.abs(resp).mean() / 6)


def hf_ratio(gray):
    """Доля энергии спектра Фурье в верхней трети частот (радиус > 2/3 от частоты Найквиста)."""
    g = gray.astype(np.float64) - gray.mean()
    p = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    n = g.shape[0]
    yy, xx = np.mgrid[:n, :n] - n // 2
    r = np.hypot(xx, yy) / (n // 2)
    return float(p[r > 2 / 3].sum() / max(p.sum(), 1e-9))


def measure_frame(args):
    """Все лица одного кадра. Кадр читаем один раз."""
    path, faces = args
    try:
        rgb = read_rgb(path)
    except Exception:
        return [{"split": f["split"], "face_id": f["face_id"], "read_ok": False} for f in faces]
    H, W = rgb.shape[:2]
    L_full, b_full = lab_L_b(rgb)
    gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rows = []
    for f in faces:
        r = {"split": f["split"], "face_id": f["face_id"], "read_ok": True}
        x, y, w, h = f["x"], f["y"], f["w"], f["h"]

        # 1) Поза: MediaPipe и YuNet на кропе x1,3
        crop = crop_face(rgb, x, y, w, h, scale=1.3, out=CROP)
        mp_out, pts = pose_mediapipe(crop)
        r.update(mp_out)
        r.update(pose_yunet(crop))

        # 2) Освещение по маске лица из разметки (не зависит от успеха MediaPipe)
        mask = polygon_mask(f["segmentation"], H, W).astype(bool)
        if mask.sum() >= 20:
            Lm = L_full[mask]
            r["face_L_mean"], r["face_L_std"] = float(Lm.mean()), float(Lm.std())
            g = gray_full[mask]
            r["overexp"], r["underexp"] = float((g >= 250).mean()), float((g <= 5).mean())
            # асимметрия: левая половина маски минус правая (граница - центр рамки)
            cx = int(round(x + w / 2))
            left, right = mask.copy(), mask.copy()
            left[:, cx:], right[:, :cx] = False, False
            if left.sum() > 10 and right.sum() > 10:
                r["lr_asym"] = float(L_full[left].mean() - L_full[right].mean())
            # фон: квадрат x2,0 вокруг лица минус маска лица
            side = 2.0 * max(w, h)
            X0, Y0 = int(max(0, x + w / 2 - side / 2)), int(max(0, y + h / 2 - side / 2))
            X1, Y1 = int(min(W, x + w / 2 + side / 2)), int(min(H, y + h / 2 + side / 2))
            ring = np.zeros_like(mask)
            ring[Y0:Y1, X0:X1] = True
            ring &= ~mask
            if ring.sum() > 50:
                r["bg_L_mean"] = float(L_full[ring].mean())

        # 3) ITA по щекам (нужны ландмарки, поэтому пропуск там же, где нет позы)
        if pts is not None:
            s0, sx0, sy0 = 1.3 * max(w, h), x + w / 2 - 0.65 * max(w, h), y + h / 2 - 0.65 * max(w, h)
            rad = max(1, int(round(0.05 * max(w, h))))  # радиус участка щеки: 5% стороны лица
            vals_L, vals_b = [], []
            for idx in (CHEEK_LEFT, CHEEK_RIGHT):
                px = int(round(sx0 + pts[idx, 0] / CROP * s0))
                py = int(round(sy0 + pts[idx, 1] / CROP * s0))
                ya, yb, xa, xb = max(0, py - rad), min(H, py + rad + 1), max(0, px - rad), min(W, px + rad + 1)
                if yb > ya and xb > xa:
                    vals_L.append(L_full[ya:yb, xa:xb].ravel())
                    vals_b.append(b_full[ya:yb, xa:xb].ravel())
            if vals_L:
                r["ita"] = ita_degrees(np.concatenate(vals_L), np.concatenate(vals_b))

        # 4) Качество кропа рамки (без запаса), 128x128 в оттенках серого
        xa, ya, xb, yb = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
        if xb - xa >= 4 and yb - ya >= 4:
            g128 = cv2.resize(gray_full[ya:yb, xa:xb], (128, 128),
                              interpolation=cv2.INTER_AREA if (xb - xa) > 128 else cv2.INTER_CUBIC)
            r["sharp_lap"] = float(cv2.Laplacian(g128, cv2.CV_64F).var())
            r["noise_est"] = noise_sigma(g128)
            r["hf_ratio"] = hf_ratio(g128)
        rows.append(r)
    return rows


def run(split, workers=12, limit=None):
    frames, faces = load_split(split)
    cols = ["split", "face_id", "image_id", "x", "y", "w", "h", "segmentation"]
    by_frame = {k: g[cols].to_dict("records") for k, g in faces.groupby("image_id")}
    jobs = [(p, by_frame[i]) for i, p in zip(frames["image_id"], frames["path"]) if i in by_frame]
    if limit:
        jobs = jobs[:limit]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(measure_frame, jobs, chunksize=16):
            rows += part
    out = pd.DataFrame(rows).sort_values("face_id").reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    name = f"attr_raw_{split}.parquet" if not limit else f"attr_raw_{split}_test.parquet"
    out.to_parquet(CACHE / name)
    print(split, "faces", len(out), "pose_ok", round(out["pose_ok"].mean(), 3))


if __name__ == "__main__":
    args = sys.argv[1:]
    limit = None
    if args and args[0].startswith("--limit="):
        limit = int(args.pop(0).split("=")[1])
    for s in args:
        run(s, limit=limit)
