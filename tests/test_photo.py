# Подготовка файла и пересчёт балла, без сервера.
import json

import numpy as np
import pytest
from conftest import picture
from PIL import Image

from service.logic.photo import read_photo
from service.logic.predictor import to_scale


@pytest.mark.parametrize("mode, format", [("RGB", "JPEG"), ("L", "JPEG"), ("CMYK", "JPEG"),
                                          ("RGBA", "PNG"), ("P", "PNG"), ("LA", "PNG")])
def test_any_mode_becomes_rgb(mode, format):
    rgb = read_photo(picture(mode, format=format))
    assert rgb.shape == (300, 400, 3) and rgb.dtype == np.uint8


def test_photo_is_rotated_by_exif():
    """Телефон записал кадр на боку и пометил: поверни на 90 градусов."""
    exif = Image.Exif()
    exif[0x0112] = 6
    rgb = read_photo(picture(format="JPEG", exif=exif))
    assert rgb.shape == (400, 300, 3)                   # ширина и высота поменялись местами
    assert rgb[:20].mean() < rgb[-20:].mean()           # тёмный левый край стал верхним


def test_score_and_threshold_use_one_scale():
    """Решение в шкале 0..1 такое же, как у сырого выхода сети."""
    with open("models/dfake_thresholds.json") as file:
        threshold = json.load(file)["all"]["threshold"]
    for logit in (threshold - 0.001, threshold, threshold + 0.001, -30.0, 30.0):
        assert (to_scale(logit) >= to_scale(threshold)) == (logit >= threshold)
