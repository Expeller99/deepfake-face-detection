# Метрики качества детектора для шага 14 (и дальше для всего проекта).
# Положительный класс = fake (y = 1), score = «уверенность, что fake».
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

MIN_PER_CLASS = 200  # правило плана: при < 200 лиц на класс оценка ненадёжна (SE AUC ~ 0,03)


def tpr_at_fpr(y, s, fpr_max=0.01):
    """Доля пойманных fake, если ложно обвиняем не больше fpr_max настоящих лиц (0..1)."""
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def eer(y, s):
    """Equal Error Rate: ошибка в точке, где доля ложных тревог = доле пропусков (0..0,5)."""
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    k = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[k] + fnr[k]) / 2)


def ece(y, p, bins=10):
    """Expected Calibration Error: средний разрыв между уверенностью и долей fake в корзинах (0..1)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def basic(y, s):
    y, s = np.asarray(y), np.asarray(s)
    return {"auc": roc_auc_score(y, s), "tpr@1%": tpr_at_fpr(y, s), "eer": eer(y, s)}


def boot_ci(y, s, groups, fn=roc_auc_score, n=300, seed=42):
    """95% интервал бутстрэпом по ГРУППАМ (исходным фото): копии одного фото попадают
    в выборку вместе, иначе интервал получится слишком узким."""
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    codes, uniq = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(codes))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[g]:starts[g + 1]] for g in pick])
        if len(np.unique(y[idx])) == 2:
            vals.append(fn(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5])


def report(df, score_col="score", by=None, ci=True):
    """Таблица метрик (по всему набору или по бинам столбца by).
    Бины с < MIN_PER_CLASS лиц какого-то класса помечаем как «мало данных» (NaN)."""
    groups = [("все", df)] if by is None else list(df.groupby(by, observed=True))
    rows = []
    for name, g in groups:
        n_real, n_fake = int((g["y_fake"] == 0).sum()), int((g["y_fake"] == 1).sum())
        row = {"группа": name, "n_real": n_real, "n_fake": n_fake}
        if min(n_real, n_fake) >= MIN_PER_CLASS:
            row.update(basic(g["y_fake"], g[score_col]))
            if ci:
                lo, hi = boot_ci(g["y_fake"], g[score_col], g["source_id"])
                row["auc_95ci"] = f"[{lo:.3f}; {hi:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)
