# Фото -> лица -> оценка «подделка или нет». Основа для сервиса.
#
#   1. prep.photo_to_faces: YuNet находит лица, каждое выравниваем по 5 точкам в кроп 256 px (запас x1,6).
#   2. Берём центральные 208 px (запас x1,3) и уменьшаем до 224 px, как при обучении.
#   3. ResNet-18 выдаёт логит: чем больше, тем вероятнее подделка.
#   4. Порог: 99-й перцентиль оценок настоящих лиц из части calib (Train OpenForensics, лица не из обучения).
#      На чистых фото OpenForensics это примерно 1% ложных тревог, на чужих фото может быть иначе.
#
# Две модели (сид 42, чекпойнт 3):
#   flip  базовая: аугментация только отражением; лучше на чистых мелких лицах;
#   all   все аугментации вместе: устойчивее к сжатию, размытию и шуму, меньше ложных тревог на крупных лицах;
#   big_all  как all, но в обучении больше крупных настоящих лиц (при том же объёме).
#
# Пример:   python src/pipeline.py photo.jpg --model all
#           из кода: m = load_model("all"); score_photo(rgb, m)
#
# Подготовка файлов моделей (один раз, из кэша обучения):  python src/pipeline.py --export [flip all big_all]
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep import OUT, VIEW, photo_to_faces  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
INP = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # нормализация ImageNet, как при обучении
STD = np.array([0.229, 0.224, 0.225], np.float32)
MIN_SIDE = 32     # сторона лица sqrt(w*h): лица меньше 32 px в обучение не входили
VARIANTS = {"flip": "align_flip_100_42", "all": "align_all_100_42", "big_all": "align_all_100_42_big"}


def export(variants=None):
    """Копирует веса моделей в models/ и дописывает их пороги в models/dfake_thresholds.json.
    variants: какие модели выгрузить (по умолчанию все из VARIANTS); остальные записи не трогаем."""
    import pandas as pd
    import torch
    cache = ROOT / "results" / "cache" / "cp3"
    y = pd.read_parquet(cache / "index.parquet")["y_fake"].to_numpy()
    path = MODELS / "dfake_thresholds.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    for v in variants or VARIANTS:
        run = VARIANTS[v]
        s = pd.read_parquet(cache / f"scores_{run}.parquet")
        cal = s[(s["part"] == "calib") & (s["degrade"] == "clean")]
        thr = float(np.quantile(cal["score"][y[cal["row"]] == 0], 0.99))
        torch.save(torch.load(cache / f"net_{run}.pt", map_location="cpu"), MODELS / f"dfake_{v}.pt")
        info[v] = {"run": run, "threshold": thr, "n_calib_real": int((y[cal["row"]] == 0).sum())}
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def load_model(variant="all", device="cpu"):
    """Сеть и её порог. device="cpu" по умолчанию: одно фото быстро считается и без видеокарты."""
    import torch
    import torchvision
    net = torchvision.models.resnet18(weights=None)
    net.fc = torch.nn.Linear(512, 1)
    net.load_state_dict(torch.load(MODELS / f"dfake_{variant}.pt", map_location="cpu"))
    net.eval().to(device)
    thr = json.loads((MODELS / "dfake_thresholds.json").read_text())[variant]["threshold"]
    return {"net": net, "threshold": thr, "device": device, "variant": variant}


def to_input(crop):
    """Кроп 256x256 -> центр 208 px -> 224 px, нормализованный, CHW."""
    a = (OUT - VIEW) // 2
    v = crop[a:a + VIEW, a:a + VIEW]
    v = cv2.resize(v, (INP, INP), interpolation=cv2.INTER_CUBIC)   # 208 -> 224: увеличение, как в обучении
    return ((v.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def score_faces(crops, model):
    """Логиты для списка кропов 256x256x3 (RGB, uint8)."""
    import torch
    if not len(crops):
        return np.zeros(0, np.float32)
    x = torch.from_numpy(np.stack([to_input(c) for c in crops])).to(model["device"])
    with torch.no_grad():
        return model["net"](x).squeeze(1).cpu().numpy()


def score_photo(rgb, model):
    """Фото RGB uint8 -> список лиц: рамка (x, y, w, h), уверенность детектора, логит, вероятность, вердикт,
    флаг «лицо меньше MIN_SIDE», кроп."""
    faces = photo_to_faces(rgb)
    logits = score_faces([f["crop"] for f in faces], model)
    out = []
    for f, s in zip(faces, logits):
        out.append({"box": [int(round(t)) for t in f["box"]], "det_score": float(f["det_score"]),
                    "logit": float(s), "prob_fake": float(1 / (1 + np.exp(-s))),
                    "fake": bool(s >= model["threshold"]),
                    "small": bool(np.sqrt(f["box"][2] * f["box"][3]) < MIN_SIDE), "crop": f["crop"]})
    return out


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"не удалось прочитать {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    if "--export" in sys.argv:
        names = [a for a in sys.argv[1:] if a in VARIANTS]
        print(json.dumps(export(names or None), indent=2, ensure_ascii=False))
        sys.exit()
    variant = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "all"
    m = load_model(variant)
    for p in [a for a in sys.argv[1:] if not a.startswith("--") and a != variant]:
        faces = score_photo(read_rgb(p), m)
        print(f"{p}: лиц {len(faces)}, модель {variant}, порог {m['threshold']:.3f}")
        for i, f in enumerate(faces):
            print(f"  лицо {i}: рамка {f['box']}, логит {f['logit']:.3f}, "
                  f"{'подделка' if f['fake'] else 'настоящее'}"
                  f"{' (лицо меньше 32 px, оценка ненадёжна)' if f['small'] else ''}")
