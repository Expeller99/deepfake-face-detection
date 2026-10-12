# Общие функции для работы с OpenForensics: пути, чтение разметки COCO,
# маски лиц, квадратные кропы и рисование кадров с рамками.
# Модуль импортируется и из ноутбука, и из фоновых скриптов (of_scan.py, of_attributes.py).
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image

# Корень проекта: папка, в которой лежит src/
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "openforensics"
IMAGES = DATA / "images"
ANNOT = DATA / "annotations"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"

# Переменная окружения OF_SPLITS нужна только для отладочного прогона на части сплитов
SPLITS = os.environ.get("OF_SPLITS", "Train,Val,Test-Dev").split(",")
LABEL_NAME = {0: "real", 1: "fake"}

# Цвета. На фотографиях рамки чисто зелёные и красные (просьба пользователя),
# плюс буква R/F, чтобы различие не держалось только на цвете.
BOX_RGB = {0: (0, 220, 0), 1: (255, 40, 40)}
# На графиках берём пару из проверенной палитры скилла dataviz:
# она различима и при нарушениях цветового зрения.
PLOT_COLOR = {"real": "#1baf7a", "fake": "#eb6834"}
SPLIT_COLOR = {"Train": "#2a78d6", "Val": "#4a3aa7", "Test-Dev": "#eda100"}

SEED = 42


def load_split(split):
    """Читает JSON-разметку сплита и возвращает две таблицы.

    frames: строка = кадр (файл), faces: строка = лицо (аннотация).
    Полигоны маски сохраняем как есть (список списков координат),
    они понадобятся для рисования и для масок лица.
    """
    with open(ANNOT / f"{split}_poly.json") as f:
        coco = json.load(f)

    frames = pd.DataFrame(coco["images"]).rename(columns={"id": "image_id"})
    frames["split"] = split
    # В JSON путь вида 'Images/Val/xxx.jpg', а на диске 'images/Val/xxx.jpg'
    frames["path"] = [str(IMAGES / split / Path(fn).name) for fn in frames["file_name"]]

    faces = pd.DataFrame(coco["annotations"]).rename(columns={"id": "face_id"})
    faces["split"] = split
    faces["label"] = faces["category_id"].map(LABEL_NAME)
    # bbox в COCO: [x левого края, y верхнего края, ширина, высота] в пикселях
    faces[["x", "y", "w", "h"]] = pd.DataFrame(faces["bbox"].tolist(), index=faces.index)
    faces = faces.drop(columns=["bbox"])
    return frames, faces


def load_all():
    """Все три сплита в двух общих таблицах. Ключ лица: (split, face_id)."""
    fr, fa = [], []
    for s in SPLITS:
        a, b = load_split(s)
        fr.append(a)
        fa.append(b)
    return pd.concat(fr, ignore_index=True), pd.concat(fa, ignore_index=True)


def read_rgb(path):
    """Кадр как массив RGB (uint8). EXIF-поворот здесь НЕ применяем:
    в шаге 2 проверено, что у всех кадров Orientation = 1 (поворота нет)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def polygon_mask(segmentation, height, width):
    """Бинарная маска лица (0/1) из полигонов COCO.
    У одного лица может быть несколько полигонов (например, лицо перекрыто рукой)."""
    mask = np.zeros((height, width), np.uint8)
    for poly in segmentation:
        pts = np.array(poly, dtype=np.float64).reshape(-1, 2)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


def polygon_area(segmentation):
    """Площадь полигонов по формуле шнурования (shoelace), в пикселях."""
    total = 0.0
    for poly in segmentation:
        p = np.array(poly, dtype=np.float64).reshape(-1, 2)
        x, y = p[:, 0], p[:, 1]
        total += 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return total


def square_box(x, y, w, h, scale=1.3):
    """Квадрат вокруг лица: центр рамки, сторона = scale * max(w, h).
    Так режут лица в FaceForensics++ и DeepfakeBench (scale = 1.3)."""
    cx, cy = x + w / 2, y + h / 2
    side = scale * np.maximum(w, h)  # np.maximum работает и для чисел, и для массивов
    return cx - side / 2, cy - side / 2, side


def crop_face(img, x, y, w, h, scale=1.3, out=256):
    """Квадратный кроп лица размером out x out.
    Если квадрат выходит за край кадра, недостающее заполняем серым (127),
    чтобы не сдвигать лицо из центра."""
    x0, y0, side = square_box(x, y, w, h, scale)
    x0, y0, side = int(round(x0)), int(round(y0)), max(int(round(side)), 1)
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        x0, y0 = x0 + pad, y0 + pad
    crop = img[y0:y0 + side, x0:x0 + side]
    # INTER_AREA корректно уменьшает, INTER_CUBIC аккуратнее увеличивает
    interp = cv2.INTER_AREA if side > out else cv2.INTER_CUBIC
    return cv2.resize(crop, (out, out), interpolation=interp)


def draw_faces(img, faces_of_frame, masks=True, thickness=None, letters=True):
    """Рисует на копии кадра рамки (real зелёная, fake красная), полупрозрачные маски
    и буквы R/F. faces_of_frame: строки таблицы faces одного кадра."""
    out = img.copy()
    H, W = out.shape[:2]
    t = thickness or max(2, int(round(max(H, W) / 400)))
    if masks:
        overlay = out.copy()
        for _, f in faces_of_frame.iterrows():
            m = polygon_mask(f["segmentation"], H, W).astype(bool)
            overlay[m] = BOX_RGB[f["category_id"]]
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for _, f in faces_of_frame.iterrows():
        c = BOX_RGB[f["category_id"]]
        x, y, w, h = int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"])
        cv2.rectangle(out, (x, y), (x + w, y + h), c, t)
        if letters:
            txt = "R" if f["category_id"] == 0 else "F"
            cv2.putText(out, txt, (x, max(y - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, t / 3), c, max(1, t // 2), cv2.LINE_AA)
    return out


def dhash(gray_img, size=8):
    """dHash (difference hash), 64 бита.
    1) уменьшаем картинку до 9x8 пикселей (остаётся только грубая структура);
    2) для каждого пикселя пишем бит «ярче ли он соседа справа»;
    3) 8 строк x 8 сравнений = 64 бита, упакованные в одно число uint64.
    Похожие картинки дают хэши, отличающиеся в немногих битах."""
    small = cv2.resize(gray_img, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hamming(a, b):
    """Расстояние Хэмминга между uint64-хэшами: число различающихся битов (0..64).
    a и b могут быть массивами numpy (векторное сравнение)."""
    return np.bitwise_count(np.bitwise_xor(np.asarray(a, np.uint64), np.asarray(b, np.uint64)))
