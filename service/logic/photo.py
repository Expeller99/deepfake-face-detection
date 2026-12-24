# Проверка файла и превращение его в картинку, понятную модели.
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 50_000_000
HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"mif1", b"msf1"}

Image.MAX_IMAGE_PIXELS = None       # размер проверяю сам, ниже: своя граница и понятный ответ


class BadPhoto(Exception):
    """Файл не подходит. Текст ошибки уходит пользователю с кодом 400."""


def read_photo(data: bytes) -> np.ndarray:
    """Байты файла в массив RGB."""
    if len(data) > MAX_BYTES:
        raise BadPhoto("Файл больше 10 МБ")
    if data[4:8] == b"ftyp" and data[8:12] in HEIC_BRANDS:
        raise BadPhoto("Формат HEIC не поддерживается, пришлите фото в JPEG или PNG")
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG"])
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise BadPhoto("Файл не читается как картинка JPEG или PNG") from None
    # Размер известен из заголовка, до распаковки: маленький файл может развернуться в гигабайты
    if image.width * image.height > MAX_PIXELS:
        raise BadPhoto("На фото больше 50 млн пикселей")
    try:
        # Телефон часто хранит кадр на боку, а нужный поворот пишет отдельно, в EXIF
        image = ImageOps.exif_transpose(image)
        # Прозрачные, чёрно-белые и CMYK картинки тоже становятся обычными RGB
        return np.array(image.convert("RGB"))
    except (OSError, ValueError, SyntaxError):
        raise BadPhoto("Файл повреждён") from None
