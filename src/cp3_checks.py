# Чекпойнт 3: видит ли модель саму подмену или побочные подсказки.
#
#   cheater   «читер»: бустинг на побочных признаках (размер, число лиц, поза, угол, свет), без картинки
#             -> results/cp3/cheater.csv
#   pairs     одно лицо до и после подмены: размер, поза и свет одинаковы, подсказок почти нет
#             -> results/cp3/pairs.csv        доля пар, где подделка получила балл выше оригинала
#             -> results/cp3/pairs_fpr.csv    почему на оригиналах из пар больше ложных тревог
#
# Запуск: .venv/bin/python src/cp3_checks.py cheater pairs
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import RESULTS, SEED  # noqa: E402
from of_metrics import basic, boot_ci  # noqa: E402
from cp3_net import CP3, load_index  # noqa: E402
from cp3_collect import threshold  # noqa: E402

OUT = RESULTS / "cp3"
SIZE_EDGES = [0, 64, 96, 128, 192, 256, 384, 1e9]
BIG = 256                                    # «крупное»: сторона кропа x1,3 от 256 px фото


def run_cheater():
    idx = load_index()
    X = pd.DataFrame({"crop_px": 208 / idx["zoom"], "n_faces": idx["n_faces_in_frame"], "abs_yaw": idx["abs_yaw"],
                      "abs_angle": idx["angle"].abs(), "light": idx["face_L_mean"]}).astype(float)
    y, rows = idx["y_fake"].to_numpy(), []
    fit = (idx["part"] == "fit").to_numpy()
    for name, cols in [(c, [c]) for c in X] + [("all", list(X))]:
        # пропуски позы бустинг обрабатывает сам; листья крупные, чтобы не запоминать отдельные лица
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=100,
                                           random_state=SEED).fit(X.loc[fit, cols], y[fit])
        s = m.decision_function(X[cols])
        thr = np.quantile(s[(idx["part"] == "calib") & (y == 0)], 0.99)
        for part in ["val", "test"]:
            q = (idx["part"] == part).to_numpy()
            b = basic(y[q], s[q])
            lo, hi = boot_ci(y[q], s[q], idx["source_id"][q])
            rows.append({"features": name, "eval_set": part, "auc": b["auc"], "auc_lo": lo, "auc_hi": hi, "tpr1": b["tpr@1%"],
                         "eer": b["eer"], "tpr_calib": (s[q & (y == 1)] > thr).mean(), "fpr_calib": (s[q & (y == 0)] > thr).mean()})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "cheater.csv", index=False)
    print(r.round(3).to_string())


def score_files():
    """Базовая модель (5 запусков) и простые модели: (имя, признаки, seed, баллы на чистых лицах)."""
    for s in (42, 43, 44, 45, 46):
        p = CP3 / f"scores_align_flip_100_{s}.parquet"
        if p.exists():
            yield "resnet18", "image", s, pd.read_parquet(p).query("degrade == 'clean'")
    for p in sorted(CP3.glob("simple_formulas_*.parquet")) + sorted(CP3.glob("simple_resnet_*.parquet")):
        d = pd.read_parquet(p).query("degrade == 'clean' and seed == 42")
        if d["model"].iloc[0] != "constant":
            yield d["model"].iloc[0], d["features"].iloc[0], 42, d


def same_attributes_weights(real):
    """Веса остальных настоящих лиц, чтобы по размеру, резкости, шуму, позе, свету и числу лиц они были
    похожи на оригиналы из пар. Регрессия оценивает шанс p «это лицо из пары», вес = p / (1 - p)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    A = pd.DataFrame({"px": np.log(real["crop_px"]), "sharp": np.log1p(real["sharp_lap"]), "noise": np.log1p(real["noise_est"]),
                      "yaw": real["abs_yaw"], "light": real["face_L_mean"], "n": np.log(real["n_faces_in_frame"])})
    A = A.fillna(A.median())
    m = make_pipeline(StandardScaler(), PolynomialFeatures(2), LogisticRegression(C=0.1, max_iter=2000)).fit(A, real["in_pair"])
    p = m.predict_proba(A)[:, 1]
    return np.clip(p / (1 - p), 0, 10)


def run_pairs():
    idx = load_index()
    idx = idx.merge(pd.read_parquet(RESULTS / "attributes.parquet", columns=["split", "face_id", "sharp_lap", "noise_est"]),
                    on=["split", "face_id"], how="left")
    y = idx["y_fake"].to_numpy()
    idx["crop_px"] = 208 / idx["zoom"]
    idx["bin"] = pd.cut(idx["crop_px"], SIZE_EDGES, right=False).astype(str)
    rows, why = [], []
    for model, feats, seed, d in score_files():
        thr = threshold(d, y)
        sc = d.set_index("row")["score"]
        for part in ["val", "test"]:
            g = idx[idx["part"] == part].reset_index(names="row")
            p = g.pivot_table(index="face_src_id", columns="label", values="row", aggfunc="first").dropna().astype(int)
            big = idx.loc[p["real"], "crop_px"].to_numpy() >= BIG
            for size, m in [("все", np.ones(len(p), bool)), (f"<{BIG}", ~big), (f">={BIG}", big)]:
                r, f = sc.loc[p["real"][m]].to_numpy(), sc.loc[p["fake"][m]].to_numpy()
                rows.append({"model": model, "features": feats, "seed": seed, "eval_set": part, "crop_px": size, "n_pairs": len(r),
                             "fake_higher": (f > r).mean() + 0.5 * (f == r).mean(),      # ничья = половина
                             "pair_auc": roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(f))], np.r_[r, f]),
                             "fpr_calib": (r > thr).mean(), "tpr_calib": (f > thr).mean()})
            if model != "resnet18":
                continue
            # Ложные тревоги: оригиналы из пар против остальных настоящих, в том числе при равных размерах
            real = g[g["y_fake"] == 0].assign(fp=lambda t: sc.loc[t["row"]].to_numpy() > thr)
            real["in_pair"] = real["row"].isin(p["real"])
            real["w"] = same_attributes_weights(real)
            a, b = real[real["in_pair"]], real[~real["in_pair"]]
            w = a["bin"].value_counts(normalize=True)                        # доли размеров у оригиналов из пар
            rate = b.groupby("bin")["fp"].mean().reindex(w.index)
            why.append({"seed": seed, "eval_set": part, "n_in_pairs": len(a), "n_other": len(b), "median_px_in_pairs": a["crop_px"].median(),
                        "median_px_other": b["crop_px"].median(), "fpr_in_pairs": a["fp"].mean(), "fpr_other": b["fp"].mean(),
                        "fpr_other_same_sizes": (rate * w).sum() / w[rate.notna()].sum(),
                        "fpr_other_same_attrs": np.average(b["fp"], weights=b["w"]),
                        "median_sharp_in_pairs": a["sharp_lap"].median(), "median_sharp_other": b["sharp_lap"].median()})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "pairs.csv", index=False)
    why = pd.DataFrame(why)
    why.to_csv(OUT / "pairs_fpr.csv", index=False)
    print(r.groupby(["features", "model", "eval_set", "crop_px"], sort=False)[["n_pairs", "fake_higher", "pair_auc", "fpr_calib", "tpr_calib"]].mean().round(4).to_string())
    print(why.round(4).to_string())


if __name__ == "__main__":
    for a in sys.argv[1:]:
        {"cheater": run_cheater, "pairs": run_pairs}[a]()
