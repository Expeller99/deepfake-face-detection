# Чекпойнт 3, шаг Е: проверка числами того, что видно на худших примерах базовой модели.
# Для каждого свойства: какая доля ошибок (все 5 запусков) его имеет и какая доля всех лиц этого класса.
# lift = во сколько раз свойство чаще встречается среди ошибок.
# Запуск: .venv/bin/python src/cp3_error_kinds.py   -> results/cp3/error_kinds.csv (после cp3_errors.py)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import RESULTS  # noqa: E402
from cp3_net import CP3, Crops, load_index  # noqa: E402
from cp3_collect import threshold  # noqa: E402

OUT = RESULTS / "cp3"


def main():
    f = pd.read_parquet(OUT / "base_faces.parquet")
    crops = Crops("align")
    gray, chroma, tint = [], [], []
    for r in f["row"]:
        v = crops[r][24:232:2, 24:232:2]
        pad = (v == 127).all(-1)
        lab = cv2.cvtColor(v, cv2.COLOR_RGB2LAB).astype(float)[..., 1:][~pad] - 128
        gray.append(pad.mean())
        chroma.append(np.hypot(lab[:, 0], lab[:, 1]).mean())          # средняя насыщенность цвета
        tint.append(np.hypot(*lab.mean(0)))                           # общий цветной оттенок кадра
    px = 208 / f["zoom"]
    sharp_lo, sharp_hi = f["sharp_lap"].quantile([0.1, 0.9])
    props = {
        "мелкое: кроп < 96 px": px < 96, "крупное: кроп >= 256 px": px >= 256,
        "размытое: нижние 10% резкости": f["sharp_lap"] <= sharp_lo, "очень резкое: верхние 10%": f["sharp_lap"] >= sharp_hi,
        "тёмное: L < 35": f["face_L_mean"] < 35, "светлое: L > 65": f["face_L_mean"] > 65,
        "чёрно-белое": np.array(chroma) < 3, "сильный цветной оттенок: верхние 10%": np.array(tint) >= np.quantile(tint, 0.9),
        "у края кадра: серые поля > 10%": np.array(gray) > 0.10, "сосед с другой меткой в кропе": f["neighbor_opp"] >= 0.2,
        "поворот > 30 градусов": f["abs_yaw"] > 30, "поза не определена": f["abs_yaw"].isna(),
    }
    y, rows = f["y_fake"].to_numpy(), []
    for seed in (42, 43, 44, 45, 46):
        d = pd.read_parquet(CP3 / f"scores_align_flip_100_{seed}.parquet").query("degrade == 'clean'")
        thr = threshold(d, load_index()["y_fake"].to_numpy())
        pred = (d.set_index("row")["score"].loc[f["row"]].to_numpy() > thr).astype(int)
        for kind, cls in [("fp", 0), ("fn", 1)]:
            for name, m in props.items():
                m = np.asarray(m, bool)
                err, base = (y == cls) & (pred != y), y == cls
                rows.append({"kind": kind, "property": name, "seed": seed, "n_errors": err.sum(), "share_errors": m[err].mean(),
                             "share_class": m[base].mean(), "error_rate_with": (pred != y)[base & m].mean(),
                             "error_rate_without": (pred != y)[base & ~m].mean()})
    r = pd.DataFrame(rows).groupby(["kind", "property"], sort=False).mean().drop(columns="seed").reset_index()
    r["lift"] = r["share_errors"] / r["share_class"]
    r.to_csv(OUT / "error_kinds.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
