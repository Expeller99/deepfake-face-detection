# Чекпойнт 3, шаг Г (и «спектр + регрессия» для шага А): простые модели без обучения сети.
#
#   formulas   признаки по формулам (src/features.py), процессор
#   resnet     960 чисел замороженной ResNet-18 с 4 этапов, видеокарта
#   align      спектр + логистическая регрессия на старой и новой нарезке
#   models     10 моделей x 2 вида признаков, подбор настроек с кросс-валидацией по source_id
#   groups     вклад каждой группы признаков
#
# Запуск: .venv/bin/python src/cp3_simple.py formulas resnet align models groups
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import RESULTS, SEED  # noqa: E402
from cp3_net import CP3, DEGRADE, Crops, load_index, make_view  # noqa: E402
import features  # noqa: E402

cv2.setNumThreads(1)
OUT = RESULTS / "cp3"
JOBS = 6                                   # остальные ядра готовят батчи для видеокарты


# ------------------------------------------------------------------ признаки
def rows_for(idx, degrade):
    """Чистые признаки нужны всем частям, испорченные только проверочным."""
    return np.arange(len(idx)) if degrade == "clean" else np.flatnonzero(idx["part"].isin(["val", "test"]))


_crops = {}


def _formula_chunk(args):
    kind, rows, degrade = args
    if kind not in _crops:
        _crops[kind] = Crops(kind)
    out = []
    for r in rows:
        v = make_view(_crops[kind][r], {}, np.random.default_rng((0, 0, r)), degrade, inp=features.VIEW)
        out.append(features.all_features(v))
    return np.stack(out)


def run_formulas():
    idx = load_index()
    with ProcessPoolExecutor(JOBS + 2) as ex:
        for kind, degrade in [("align", "clean"), ("det", "clean")] + [("align", d) for d in DEGRADE[1:]]:
            path = CP3 / f"feat_formulas_{kind}_{degrade}.npy"
            if path.exists():
                continue
            t, rows = time.time(), rows_for(idx, degrade)
            F = np.full((len(idx), sum(features.SIZES.values())), np.nan, np.float32)
            F[rows] = np.concatenate(list(ex.map(_formula_chunk, [(kind, c, degrade) for c in np.array_split(rows, 400)])))
            assert np.isfinite(F[rows]).all()
            np.save(path, F)
            print(path.name, round(time.time() - t), "с", flush=True)


def run_resnet():
    import torch
    from cp3_net import batches, to_input
    from of_baseline import device, resnet, stage_features
    idx, dev, crops = load_index(), device(), Crops("align")
    model = resnet().to(dev).eval()
    for degrade in DEGRADE:
        path = CP3 / f"feat_resnet_align_{degrade}.npy"
        if path.exists():
            continue
        t, rows = time.time(), rows_for(idx, degrade)
        F = np.full((len(idx), 960), np.nan, np.float32)
        with torch.no_grad():
            F[rows] = np.concatenate([torch.cat(stage_features(model, to_input(x, dev)), 1).cpu().numpy()
                                      for _, x in batches(crops, np.array_split(rows, len(rows) // 256), degrade=degrade)])
        np.save(path, F)
        print(path.name, round(time.time() - t), "с", flush=True)


def load_features(kind, degrade="clean", crop="align"):
    return np.load(CP3 / f"feat_{kind}_{crop}_{degrade}.npy")


# ------------------------------------------------------------------ модели
def zoo():
    """10 моделей: (как построить, сетка настроек). Везде сначала стандартизация признаков."""
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    forest = dict(n_estimators=300, n_jobs=JOBS)
    return {
        "constant": (lambda seed, **p: DummyClassifier(strategy="prior"), [{}]),
        "knn": (lambda seed, pca, **p: _pipe(PCA(pca, random_state=0), KNeighborsClassifier(n_jobs=JOBS, weights="distance", **p)),
                [dict(pca=c, n_neighbors=k) for c in (30, 100) for k in (5, 15, 50, 100)]),
        "logreg": (lambda seed, **p: LogisticRegression(max_iter=3000, **p), [dict(C=c) for c in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)]),
        "lda": (lambda seed, **p: LinearDiscriminantAnalysis(solver="lsqr", **p),
                [dict(shrinkage=s) for s in (0.0, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.5)]),
        "naive_bayes": (lambda seed, **p: GaussianNB(**p), [dict(var_smoothing=v) for v in (1e-9, 1e-3, 0.1, 1.0, 10.0, 100.0)]),
        "linear_svm": (lambda seed, **p: LinearSVC(dual=False, **p), [dict(C=c) for c in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)]),
        "tree": (lambda seed, **p: DecisionTreeClassifier(random_state=seed, **p),
                 [dict(max_depth=d, min_samples_leaf=m) for d in (4, 7, 10, 15) for m in (20, 100)]),
        "random_forest": (lambda seed, **p: RandomForestClassifier(random_state=seed, **forest, **p),
                          [dict(max_features=f, min_samples_leaf=m) for f in ("sqrt", 0.1) for m in (1, 5)]),
        "extra_trees": (lambda seed, **p: ExtraTreesClassifier(random_state=seed, **forest, **p),
                        [dict(max_features=f, min_samples_leaf=m) for f in ("sqrt", 0.1) for m in (1, 5)]),
        "boosting": (lambda seed, **p: HistGradientBoostingClassifier(random_state=seed, early_stopping=False, max_features=0.3, **p),
                     [dict(learning_rate=lr, max_leaf_nodes=n, l2_regularization=l2, max_iter=400)
                      for lr in (0.05, 0.1) for n in (15, 31) for l2 in (0.0, 10.0)]
                     + [dict(learning_rate=0.1, max_leaf_nodes=n, l2_regularization=l2, max_iter=it)
                        for n, l2, it in [(31, 100.0, 400), (63, 10.0, 400), (63, 100.0, 400), (31, 10.0, 1000), (31, 100.0, 1000)]]),
    }


RANDOM_MODELS = {"tree", "random_forest", "extra_trees", "boosting"}     # результат зависит от seed


def _pipe(*steps):
    from sklearn.pipeline import make_pipeline
    return make_pipeline(*steps)


def score(model, X):
    """Балл «похоже на fake». У наивного Байеса вероятность округляется ровно до 1,0 у большинства лиц,
    и их нельзя упорядочить, поэтому берём разность логарифмов: порядок тот же, но без округления."""
    if hasattr(model, "predict_joint_log_proba"):
        lp = model.predict_joint_log_proba(X)
        return lp[:, 1] - lp[:, 0]
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def tune(name, X, y, groups, folds=5):
    """Подбор настроек: 5 частей по исходным фото, критерий средний AUC. Возвращает таблицу вариантов."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedGroupKFold
    from of_metrics import basic
    make, grid = zoo()[name]
    cv = list(StratifiedGroupKFold(folds, shuffle=True, random_state=SEED).split(X, y, groups))

    def one(p, k, tr, te):
        warnings.filterwarnings("ignore")
        t = time.time()
        m = basic(y[te], score(make(SEED, **p).fit(X[tr], y[tr]), X[te]))
        return {"params": repr(p), "fold": k, "auc": m["auc"], "tpr1": m["tpr@1%"], "sec": time.time() - t}

    # леса, бустинг и соседи сами занимают ядра, остальные модели считаем параллельно по вариантам
    par = 1 if name in {"random_forest", "extra_trees", "boosting", "knn"} else JOBS
    rows = Parallel(par, max_nbytes="1M")(delayed(one)(p, k, tr, te) for p in grid for k, (tr, te) in enumerate(cv))
    r = pd.DataFrame(rows).groupby("params", sort=False).agg(cv_auc=("auc", "mean"), cv_auc_std=("auc", "std"),
                                                             cv_tpr1=("tpr1", "mean"), sec=("sec", "sum")).reset_index()
    r["best"] = r["cv_auc"] == r["cv_auc"].max()
    r["best"] &= ~r["best"].duplicated() | ~r["best"]          # при равенстве берём первый
    return r


def prepare(F, idx):
    """Стандартизация по обучающей части; слишком далёкие значения обрезаем."""
    fit = (idx["part"] == "fit").to_numpy()
    m, s = F[fit].mean(0), F[fit].std(0) + 1e-6
    return fit, lambda A: np.clip((A - m) / s, -10, 10)


def fit_and_score(name, params, idx, feats, seed, meta):
    """Обучает модель на fit с лучшими настройками и пишет баллы: calib, holdout, val, test."""
    fit, norm = prepare(feats["clean"], idx)
    y = idx["y_fake"].to_numpy()
    m = zoo()[name][0](seed, **params).fit(norm(feats["clean"][fit]), y[fit])
    out = []
    for deg, F in feats.items():
        rows = rows_for(idx, deg)
        rows = rows[~fit[rows]]
        out.append(pd.DataFrame({"row": rows, "part": idx["part"].to_numpy()[rows], "degrade": deg,
                                 "score": score(m, norm(F[rows]))}))
    return pd.concat(out).assign(model=name, seed=seed, train_frac=1.0, n_train=int(fit.sum()), aug="none", **meta)


def run_align():
    idx = load_index()
    fit = (idx["part"] == "fit").to_numpy()
    y, g = idx["y_fake"].to_numpy(), idx["source_id"].to_numpy()
    for crop in ["det", "align"]:
        F = load_features("formulas", crop=crop)[:, features.columns(["radial"])]
        _, norm = prepare(F, idx)
        cv = tune("logreg", norm(F[fit]), y[fit], g[fit])
        best = eval(cv.loc[cv["best"], "params"].iloc[0])
        s = fit_and_score("logreg", best, idx, {"clean": F}, SEED, dict(features="radial", crop=crop))
        s.to_parquet(CP3 / f"simple_align_{crop}.parquet", index=False)
        print("align", crop, best, cv["cv_auc"].max(), flush=True)


def run_models():
    idx = load_index()
    fit = (idx["part"] == "fit").to_numpy()
    y, g = idx["y_fake"].to_numpy(), idx["source_id"].to_numpy()
    for kind in ["formulas", "resnet"]:
        feats = {d: load_features(kind, d) for d in DEGRADE}
        _, norm = prepare(feats["clean"], idx)
        X = norm(feats["clean"][fit])
        for name in zoo():
            path = CP3 / f"simple_{kind}_{name}.parquet"
            if path.exists():
                continue
            t = time.time()
            cv = tune(name, X, y[fit], g[fit])
            best = eval(cv.loc[cv["best"], "params"].iloc[0])
            seeds = (42, 43, 44) if name in RANDOM_MODELS else (SEED,)
            s = pd.concat([fit_and_score(name, best, idx, feats, sd, dict(features=kind, crop="align")) for sd in seeds])
            cv.assign(model=name, features=kind).to_parquet(CP3 / f"cv_{kind}_{name}.parquet", index=False)
            s.to_parquet(path, index=False)
            print(kind, name, best, "cv AUC", round(cv["cv_auc"].max(), 4), round(time.time() - t), "с", flush=True)


def run_groups():
    """Каждая группа отдельно и «все без неё»: регрессия с подбором C и бустинг с одними настройками.
    Для сравнения те же модели на каждом из 4 этапов замороженной ResNet-18."""
    from of_metrics import basic
    idx = load_index()
    fit = (idx["part"] == "fit").to_numpy()
    y, g = idx["y_fake"].to_numpy(), idx["source_id"].to_numpy()
    F = load_features("formulas")
    sets = [("only", k, F[:, features.columns([k])]) for k in features.SIZES]
    sets += [("without", k, F[:, features.columns([q for q in features.SIZES if q != k])]) for k in features.SIZES]
    sets += [("only", "all", F)]
    R = load_features("resnet")
    for k, (a, b) in {"resnet_stage1": (0, 64), "resnet_stage2": (64, 192), "resnet_stage3": (192, 448),
                      "resnet_stage4": (448, 960), "resnet_all": (0, 960)}.items():
        sets.append(("only", k, R[:, a:b]))
    bp = dict(learning_rate=0.1, max_leaf_nodes=15, l2_regularization=10.0, max_iter=400)
    rows = []
    for mode, name, X in sets:
        _, norm = prepare(X, idx)
        cv = tune("logreg", norm(X[fit]), y[fit], g[fit])
        for model, params in [("logreg", eval(cv.loc[cv["best"], "params"].iloc[0])), ("boosting", bp)]:
            s = fit_and_score(model, params, idx, {"clean": X}, SEED, {})
            thr = np.quantile(s.loc[(s["part"] == "calib") & (y[s["row"]] == 0), "score"], 0.99)
            for part in ["val", "test"]:
                q = s[s["part"] == part]
                yy = y[q["row"]]
                m = basic(yy, q["score"])
                rows.append({"group": name, "mode": mode, "n_features": X.shape[1], "model": model, "eval_set": part,
                             "auc": m["auc"], "tpr1": m["tpr@1%"], "eer": m["eer"],
                             "tpr_calib": (q["score"][yy == 1] > thr).mean(), "fpr_calib": (q["score"][yy == 0] > thr).mean()})
        print(mode, name, {r["model"] + " " + r["eval_set"]: round(r["auc"], 3) for r in rows[-4:]}, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "feature_groups.csv", index=False)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        {"formulas": run_formulas, "resnet": run_resnet, "align": run_align, "models": run_models, "groups": run_groups}[a]()
