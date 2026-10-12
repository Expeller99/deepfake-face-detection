# Шаг 2 плана EDA: сканирование всех кадров сплита.
# Для каждого кадра: читается ли файл, формат, режим цвета, размер, EXIF-поворот,
# оценка качества JPEG, MD5 файла, dHash кадра и миниатюра 64x64 для проверки пикселями.
# Для каждого лица: dHash кропа x1,3 и миниатюра 32x32.
# Результат кэшируется в results/cache/, чтобы ноутбук перезапускался за минуты.
#
# Запуск: .venv/bin/python src/of_scan.py Val
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import cv2
from PIL import Image

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from of_data import CACHE, load_split, crop_face, dhash  # noqa: E402

# Стандартная таблица квантования яркости из стандарта JPEG (Annex K),
# от неё библиотека IJG (libjpeg) строит таблицы для качества 1..100.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def ijg_table(q):
    """Таблица квантования яркости, которую libjpeg строит для качества q."""
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((STD_LUMA * s + 50) / 100), 1, 255)


def jpeg_quality(im):
    """Оценка качества JPEG по таблице квантования яркости.
    Перебираем q = 1..100 и берём то, чья IJG-таблица ближе всего к таблице файла.
    Сравниваем отсортированные значения: так не важен порядок хранения (zigzag или построчно),
    а масштабирование IJG сохраняет порядок элементов, поэтому сравнение корректно.
    Возвращает (q, is_standard): is_standard = True, если таблица совпала с IJG точно.
    Для нестандартных таблиц (свои таблицы камер, Photoshop) оценка лишь приблизительная."""
    tables = getattr(im, "quantization", None)
    if not tables:
        return np.nan, False
    t = np.sort(np.array(tables[0], dtype=float))
    dist = [np.abs(np.sort(ijg_table(q)) - t).sum() for q in range(1, 101)]
    best = int(np.argmin(dist))
    return best + 1, dist[best] == 0


def scan_frame(args):
    """Обрабатывает один кадр. args = (image_id, path, w_json, h_json, список рамок лиц)."""
    image_id, path, w_json, h_json, boxes = args
    # dhash = 0 у отсутствующих файлов, чтобы столбец всегда был целым uint64
    row = {"image_id": image_id, "exists": False, "dhash": np.uint64(0)}
    try:
        raw = open(path, "rb").read()
    except FileNotFoundError:
        return row, None, None
    row["exists"] = True
    row["bytes"] = len(raw)
    row["md5"] = hashlib.md5(raw).hexdigest()
    try:
        im = Image.open(path)
        im.load()  # load() заставляет реально декодировать файл, а не только заголовок
    except Exception as e:  # битый файл
        row["broken"] = str(e)[:100]
        return row, None, None
    row["format"], row["mode"] = im.format, im.mode
    row["w_file"], row["h_file"] = im.size
    exif = im.getexif()
    row["exif_orient"] = int(exif.get(274, 1))  # тег 274 = Orientation, 1 = без поворота
    row["n_exif_tags"] = len(exif)
    row["jpeg_q"], row["jpeg_std_table"] = jpeg_quality(im)
    row["n_qtables"] = len(getattr(im, "quantization", {}) or {})
    # Субдискретизация цвета: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0 (чаще всего)
    try:
        from PIL import JpegImagePlugin
        row["subsampling"] = JpegImagePlugin.get_sampling(im)
    except Exception:
        row["subsampling"] = -1

    rgb = np.asarray(im.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    row["gray_mean"] = float(gray.mean())
    row["dhash"] = np.uint64(dhash(gray))
    thumb = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    # Лица: квадратный кроп x1,3 (как будет видеть модель), dHash и миниатюра 32x32
    face_rows, face_thumbs = [], []
    for face_id, x, y, w, h in boxes:
        c = crop_face(gray, x, y, w, h, scale=1.3, out=64)
        face_rows.append({"face_id": face_id, "face_dhash": np.uint64(dhash(c))})
        face_thumbs.append(cv2.resize(c, (32, 32), interpolation=cv2.INTER_AREA))
    return row, thumb, (face_rows, face_thumbs)


def scan_split(split, workers=12):
    frames, faces = load_split(split)
    boxes = faces.groupby("image_id")[["face_id", "x", "y", "w", "h"]].apply(
        lambda d: list(d.itertuples(index=False, name=None)))
    jobs = [(r.image_id, r.path, r.width, r.height, boxes.get(r.image_id, []))
            for r in frames.itertuples()]

    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(scan_frame, jobs, chunksize=32))

    rows, thumbs, face_rows, face_thumbs = [], [], [], []
    for row, thumb, fr in results:
        rows.append(row)
        thumbs.append(thumb if thumb is not None else np.zeros((64, 64), np.uint8))
        if fr is not None:
            face_rows += fr[0]
            face_thumbs += fr[1]

    CACHE.mkdir(parents=True, exist_ok=True)
    scan = pd.DataFrame(rows)
    scan["dhash"] = scan["dhash"].astype("uint64")
    scan.to_parquet(CACHE / f"scan_frames_{split}.parquet")
    np.save(CACHE / f"thumbs_{split}.npy", np.stack(thumbs))  # порядок = порядок frames

    fh = pd.DataFrame(face_rows)
    order = np.argsort(fh["face_id"].values)  # приводим к порядку face_id
    fh = fh.iloc[order].reset_index(drop=True)
    fh.to_parquet(CACHE / f"scan_faces_{split}.parquet")
    np.save(CACHE / f"face_thumbs_{split}.npy", np.stack(face_thumbs)[order])
    print(split, "frames", len(scan), "exist", int(scan["exists"].sum()), "faces hashed", len(fh))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        scan_split(s)
