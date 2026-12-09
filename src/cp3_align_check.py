# Чекпойнт 3, шаг А: не подсказывает ли сама нарезка ответ.
#
#   align_features.csv  AUC одного числа (масштаб, угол, доля серых полей и т. д.) по частям данных
#   align_pairs.csv     пары «одно лицо в настоящей и в поддельной копии кадра»: отличаются ли
#                       масштаб и угол преобразования. Здесь различие состава классов исключено.
#
# Запуск: .venv/bin/python src/cp3_align_check.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import RESULTS  # noqa: E402
from cp3_net import Crops, load_index  # noqa: E402

OUT = RESULTS / "cp3"


def main():
    idx = load_index()
    crops = Crops("align")
    idx["gray_share"] = [(crops[i][24:232:4, 24:232:4] == 127).all(-1).mean() for i in idx.index]
    idx["crop_side_px"] = 208 / idx["zoom"]                                    # сторона кропа x1,3 в пикселях фото
    det = np.maximum(idx["det_w"], idx["det_h"])
    idx["side_to_box"] = idx["crop_side_px"] / det                             # насколько кроп шире рамки детектора
    idx["abs_angle"] = idx["angle"].abs()
    idx["det_side_px"] = det
    cols = {"crop_side_px": "сторона нового кропа, px фото", "det_side_px": "рамка детектора (старая нарезка), px",
            "face_side_px": "рамка разметки, px", "side_to_box": "новый кроп / рамка детектора",
            "angle": "угол поворота", "abs_angle": "угол без знака", "gray_share": "доля серых полей"}
    rows = []
    for part, g in idx.groupby("part"):
        for c, name in cols.items():
            rows.append({"part": part, "feature": c, "name": name, "auc": roc_auc_score(g["y_fake"], g[c]),
                         "median_real": g.loc[g["y_fake"] == 0, c].median(), "median_fake": g.loc[g["y_fake"] == 1, c].median()})
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "align_features.csv", index=False)
    print(f.pivot(index="feature", columns="part", values="auc").round(3))

    p = idx.groupby(["face_src_id", "label"])[["crop_side_px", "side_to_box", "det_side_px", "face_side_px", "angle", "gray_share"]].mean().unstack().dropna()
    rows = []
    for c in ["crop_side_px", "det_side_px", "face_side_px", "side_to_box"]:
        r = p[c]["fake"] / p[c]["real"]
        rows.append({"feature": c, "name": cols[c], "what": "fake / real", "n_pairs": len(p), "median": r.median(),
                     "q25": r.quantile(.25), "q75": r.quantile(.75), "share_fake_greater": (r > 1).mean(),
                     "pair_auc": roc_auc_score(np.r_[np.zeros(len(p)), np.ones(len(p))], np.r_[p[c]["real"], p[c]["fake"]])})
    for c in ["angle", "gray_share"]:
        r = p[c]["fake"] - p[c]["real"]
        rows.append({"feature": c, "name": cols[c], "what": "fake - real", "n_pairs": len(p), "median": r.median(),
                     "q25": r.quantile(.25), "q75": r.quantile(.75), "share_fake_greater": (r > 0).mean(),
                     "pair_auc": roc_auc_score(np.r_[np.zeros(len(p)), np.ones(len(p))], np.r_[p[c]["real"], p[c]["fake"]])})
    p = pd.DataFrame(rows)
    p.to_csv(OUT / "align_pairs.csv", index=False)
    print(p.drop(columns="name").round(3).to_string())


if __name__ == "__main__":
    main()
