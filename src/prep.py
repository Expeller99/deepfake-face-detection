# Единая подготовка лица: «фото -> выровненные лица». Одна и та же функция для OpenForensics,
# для чужих датасетов и для будущего сервиса, чтобы модель всегда видела лица одинаково.
#
#   1. YuNet находит лица и 5 точек: глаза, кончик носа, углы рта.
#   2. Подбираем преобразование подобия (поворот, масштаб, сдвиг), которое лучше всего переводит
#      эти 5 точек в стандартные места (шаблон ArcFace 112x112, его же берут DeepfakeBench и GenD).
#   3. Вырезаем лицо с запасом x1,6 в квадрат 256 px. Центральные 208 px = запас x1,3
#      (256 * 1,3 / 1,6 = 208): это вход моделей, остальное нужно аугментации масштабом.
#
# Метка и разметка датасета здесь не участвуют, поэтому нарезка не может «подсмотреть» ответ.
#
# Пример:  faces = photo_to_faces(rgb);  faces[0]["crop"] это массив 256x256x3
import numpy as np
import cv2
from pathlib import Path

YUNET = Path(__file__).resolve().parents[1] / "models" / "yunet.onnx"
OUT, SCALE = 256, 1.6          # размер кропа в кэше и запас вокруг лица
VIEW = 208                     # центр кропа = запас x1,3
GRAY = (127, 127, 127)         # чем заливаем поля за краем кадра
MAX_SIDE = 1280                # большие кадры уменьшаем перед поиском лиц (так же было в EDA)

# Где должны оказаться точки в квадрате 112x112: глаз слева на картинке, глаз справа, нос, углы рта
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]])
POINT_NAMES = ["eye_l", "eye_r", "nose", "mouth_l", "mouth_r"]

_det = None


def _detector():
    global _det
    if _det is None:            # уверенность от 0,6, NMS 0,3: те же настройки, что в EDA
        _det = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 200)
    return _det


def _detect_at(rgb, max_side):
    H, W = rgb.shape[:2]
    k = min(1.0, max_side / max(H, W))
    img = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else rgb
    det = _detector()
    det.setInputSize((img.shape[1], img.shape[0]))
    _, res = det.detect(np.ascontiguousarray(img[:, :, ::-1]))      # YuNet ждёт BGR
    if res is None:
        return []
    # столбцы выхода: 0-3 рамка, 4-13 пять точек, 14 уверенность
    return [{"box": f[:4].astype(float) / k, "points": f[4:14].reshape(5, 2).astype(float) / k,
             "det_score": float(f[14])} for f in res]


def detect_faces(rgb):
    """Список лиц: рамка (x, y, w, h), 5 точек и уверенность, в пикселях исходного фото.
    Если на большом размере ничего не нашлось (лицо во весь кадр), ищем на уменьшенной копии."""
    for side in (MAX_SIDE, 640, 320):
        found = _detect_at(rgb, side)
        if found:
            return found
    return []


def fit_similarity(points, out=OUT, scale=SCALE):
    """Преобразование подобия «фото -> кроп» методом наименьших квадратов.
    Точку (x, y) пишем комплексным числом x + iy: тогда поворот с масштабом это умножение
    на одно комплексное число z, и оно находится в одну строчку.
    Возвращает матрицу 2x3, масштаб (пикселей кропа на пиксель фото) и угол в градусах."""
    side = 112 * scale
    dst = (TEMPLATE + (side - 112) / 2) * out / side       # шаблон с запасом по краям, в пикселях кропа
    a = points[:, 0] + 1j * points[:, 1]
    b = dst[:, 0] + 1j * dst[:, 1]
    a0, b0 = a - a.mean(), b - b.mean()
    z = (a0.conj() * b0).sum() / (np.abs(a0) ** 2).sum()
    t = b.mean() - z * a.mean()
    M = np.array([[z.real, -z.imag, t.real], [z.imag, z.real, t.imag]])
    return M, float(abs(z)), float(np.degrees(np.angle(z)))


def warp_face(rgb, M, zoom, out=OUT):
    """Применяет преобразование M к фото. Если лицо нужно УМЕНЬШИТЬ, warpAffine берёт только
    соседние пиксели и пропускает остальные: мелкие детали превращаются в ложную рябь (алиасинг),
    которую модель примет за след подделки. Поэтому сначала вырезаем лицо в k раз крупнее (без потери
    пикселей), а потом честно усредняем квадраты k x k."""
    k = int(np.ceil(1 / zoom)) if zoom < 1 else 1
    Mk = M * k
    Mk[:, 2] += (k - 1) / 2                                  # центры пикселей при увеличении в k раз
    big = cv2.warpAffine(rgb, Mk, (out * k, out * k), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=GRAY)
    return cv2.resize(big, (out, out), interpolation=cv2.INTER_AREA) if k > 1 else big


def align_face(rgb, points, out=OUT, scale=SCALE):
    """Выровненный кроп по 5 точкам и параметры преобразования."""
    M, zoom, angle = fit_similarity(points, out, scale)
    return warp_face(rgb, M, zoom, out), {"zoom": zoom, "angle": angle}


def photo_to_faces(rgb):
    """Главная функция: фото (RGB, uint8) -> список найденных лиц с выровненными кропами."""
    faces = detect_faces(rgb)
    for f in faces:
        f["crop"], info = align_face(rgb, f["points"])
        f.update(info)
    return faces
