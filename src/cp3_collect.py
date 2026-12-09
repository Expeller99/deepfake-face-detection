# Чекпойнт 3: сводит баллы всех готовых запусков в таблицы results/cp3/.
# Можно запускать в любой момент: в таблицы попадёт то, что уже посчитано.
#
#   runs.csv       строка = модель x набор x порча (один запуск может входить в несколько опытов exp)
#   logs.csv       ход обучения сети по эпохам
#   simple_cv.csv  подбор настроек простых моделей
#   ci.csv         95% интервалы на чистых лицах, бутстрэп по исходным фото (source_id)
#
# Порог calib: балл, выше которого лежит 1% настоящих лиц части calib (5 тыс.). Он выбран заранее,
# по чистым лицам, и не меняется для испорченных. tpr1 это TPR при FPR 1%, порог на самом наборе.
#
# Запуск: .venv/bin/python src/cp3_collect.py [ci]
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import RESULTS  # noqa: E402
from of_metrics import basic, boot_ci, tpr_at_fpr  # noqa: E402
from cp3_net import CP3, load_index  # noqa: E402

OUT = RESULTS / "cp3"
KEYS = ["model", "features", "crop", "aug", "train_frac", "n_train", "seed"]


def threshold(s, y):
    cal = s[(s["part"] == "calib") & (s["degrade"] == "clean")]
    return float(np.quantile(cal["score"][y[cal["row"]] == 0], 0.99))


def metrics(s, y, parts=("val", "test")):
    """Метрики одного запуска на всех наборах и видах порчи."""
    thr, rows = threshold(s, y), []
    for (part, deg), q in s[s["part"].isin(parts)].groupby(["part", "degrade"], sort=False):
        yy, sc = y[q["row"]], q["score"].to_numpy()
        m = basic(yy, sc)
        rows.append({"eval_set": part, "degrade": deg, "auc": m["auc"], "tpr1": m["tpr@1%"],
                     "tpr_calib": (sc[yy == 1] > thr).mean(), "fpr_calib": (sc[yy == 0] > thr).mean(), "eer": m["eer"]})
    return pd.DataFrame(rows)


def experiments(r):
    """В какие опыты входит запуск сети."""
    if r["model"] != "resnet18":                # в обучение добавлены крупные настоящие лица
        return ["big_all"] if r["aug"] == "all" else ["big"]
    if r["crop"] == "det":
        return ["align"]
    out = []
    if r["aug"] == "flip" and r["train_frac"] == 1:
        out += ["base"] + (["align"] if r["seed"] in (42, 43) else []) + (["curve"] if r["seed"] <= 44 else [])
    if r["aug"] == "flip" and r["train_frac"] < 1:
        out.append("curve")
    if r["train_frac"] == 1 and r["seed"] <= 44:
        out.append("aug")
    if r["aug"] == "flip" and r["train_frac"] == 1 and r["seed"] <= 44:
        out.append("big")                       # базовая модель тех же seed: сравнение для опыта с крупными лицами
    if r["aug"] == "all" and r["train_frac"] == 1 and r["seed"] <= 44:
        out.append("big_all")                   # то же для крупных лиц вместе со всеми аугментациями
    return out


def save(df, path):
    """Запись целиком через временный файл: читающий никогда не увидит таблицу наполовину."""
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def all_runs():
    """Перебирает готовые запуски: (опыты, описание, баллы)."""
    for p in sorted(CP3.glob("scores_*.parquet")):
        s = pd.read_parquet(p)
        meta = dict(s.iloc[0][["crop", "aug", "train_frac", "n_train", "seed"]], model="resnet18", features="image")
        ts = s["train_set"].iloc[0] if "train_set" in s else "fit"
        if ts != "fit":
            meta["model"] = f"resnet18_{ts}"
        yield experiments(meta), meta, s
    for p in sorted(CP3.glob("simple_*.parquet")):
        for _, s in pd.read_parquet(p).groupby("seed"):
            meta = dict(s.iloc[0][KEYS])
            yield (["align"] if p.name.startswith("simple_align") else ["simple"]), meta, s


def main(with_ci):
    idx = load_index()
    y, src = idx["y_fake"].to_numpy(), idx["source_id"].to_numpy()
    runs, ci = [], []
    for exps, meta, s in all_runs():
        m = metrics(s, y)
        runs += [m.assign(exp=e, **meta) for e in exps]
        if "align" in exps:                         # нарезку выбираем по holdout, а не по Val
            runs.append(metrics(s, y, ["holdout"]).assign(exp="align", **meta))
        if with_ci and meta["model"] != "constant":
            for part in ["val", "test"]:
                q = s[(s["part"] == part) & (s["degrade"] == "clean")]
                for metric, fn in [("auc", None), ("tpr1", tpr_at_fpr)]:
                    kw = {} if fn is None else {"fn": fn}
                    lo, hi = boot_ci(y[q["row"]], q["score"], src[q["row"]], **kw)
                    ci.append({**meta, "exp": "+".join(exps), "eval_set": part, "metric": metric, "lo": lo, "hi": hi})
    runs = pd.concat(runs)[["exp"] + KEYS + ["eval_set", "degrade", "auc", "tpr1", "tpr_calib", "fpr_calib", "eer"]]
    save(runs.sort_values(["exp", "features", "model", "crop", "aug", "train_frac", "seed", "eval_set", "degrade"]), OUT / "runs.csv")
    logs = [pd.read_parquet(p) for p in sorted(CP3.glob("log_*.parquet"))]
    if logs:
        save(pd.concat(logs), OUT / "logs.csv")
    cv = [pd.read_parquet(p) for p in sorted(CP3.glob("cv_*.parquet"))]
    if cv:
        save(pd.concat(cv), OUT / "simple_cv.csv")
    if ci:
        save(pd.DataFrame(ci), OUT / "ci.csv")
    return runs


if __name__ == "__main__":
    r = main("ci" in sys.argv)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    g = r[r["degrade"] == "clean"].groupby(["exp", "features", "model", "crop", "aug", "train_frac", "eval_set"])
    print(g[["auc", "tpr1", "tpr_calib", "fpr_calib"]].agg(["mean", "std"]).round(4).to_string())
