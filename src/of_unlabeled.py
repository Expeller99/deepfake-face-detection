# Шаг 3 плана EDA: поиск НЕРАЗМЕЧЕННЫХ лиц.
# Детектор YuNet ищет лица на полном кадре; лицо считаем неразмеченным, если его рамка
# почти не пересекается ни с одной рамкой из JSON. Такие лица не real и не fake по разметке,
# но попадают в кропы соседей и в контекст «весь кадр».
#
# Запуск: .venv/bin/python src/of_unlabeled.py Val Test-Dev Train
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import ROOT, CACHE, load_split  # noqa: E402

_det = None


def detector():
    global _det
    if _det is None:
        # порог уверенности 0,6 (ниже - много ложных срабатываний), NMS 0,3
        _det = cv2.FaceDetectorYN.create(str(ROOT / "models" / "yunet.onnx"), "", (320, 320), 0.6, 0.3, 200)
    return _det


def coverage(det_box, ann_boxes):
    """Какая доля рамки детекции покрыта самой «покрывающей» рамкой из разметки (0..1)."""
    x, y, w, h = det_box
    best = 0.0
    for ax, ay, aw, ah in ann_boxes:
        iw = max(0.0, min(x + w, ax + aw) - max(x, ax))
        ih = max(0.0, min(y + h, ay + ah) - max(y, ay))
        best = max(best, iw * ih / max(w * h, 1e-9))
    return best


def run_frame(args):
    split, image_id, path, boxes = args
    img = cv2.imread(path)  # BGR; EXIF-поворотов в датасете нет (шаг 2)
    if img is None:
        return []
    H, W = img.shape[:2]
    scale = min(1.0, 1280 / max(H, W))  # очень большие кадры уменьшаем
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    det = detector()
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    rows = []
    if faces is None:
        return rows
    for f in faces:
        box = [float(v) / scale for v in f[:4]]
        rows.append({"split": split, "image_id": image_id, "det_x": box[0], "det_y": box[1], "det_w": box[2],
                     "det_h": box[3], "det_score": float(f[14]), "covered": coverage(box, boxes)})
    return rows


def run(split, workers=12):
    frames, faces = load_split(split)
    boxes = faces.groupby("image_id")[["x", "y", "w", "h"]].apply(lambda d: d.to_numpy(float).tolist())
    jobs = [(split, i, p, boxes[i]) for i, p in zip(frames["image_id"], frames["path"])]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(run_frame, jobs, chunksize=16):
            rows += part
    out = pd.DataFrame(rows)
    out.to_parquet(CACHE / f"yunet_frames_{split}.parquet")
    print(split, "detections", len(out), "uncovered (<0.3)", int((out["covered"] < 0.3).sum()))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
