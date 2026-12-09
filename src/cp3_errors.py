# Чекпойнт 3, шаг Е: где ошибается базовая модель (ResNet-18, отражение, seed 42).
#
#   confusion.csv     матрица ошибок при пороге с calib, Val и Test-Dev, все 5 seed
#   errors.parquet    30 самых уверенных ошибок каждого вида на каждом наборе, с атрибутами лица
#   base_faces.parquet  все лица Val и Test-Dev: балл, порог, вид ответа (ok / fp / fn), атрибуты
#   base_neighbors.csv  базовая модель на всех лицах и без лиц, где в кроп попал сосед с другой меткой
#   error_groups.csv  качество по группам: размер, поза, свет, число лиц, резкость (все 5 seed)
#
# margin = балл минус порог: насколько модель уверена в неверном ответе (в логитах).
# Запуск: .venv/bin/python src/cp3_errors.py           (базовая модель)
#         .venv/bin/python src/cp3_errors.py compare   (другие варианты: error_groups_all.csv, size_compare.csv)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import RESULTS  # noqa: E402
from of_metrics import basic  # noqa: E402
from cp3_net import BIG, CP3, load_index, run_name  # noqa: E402
from cp3_collect import metrics, save, threshold  # noqa: E402

OUT = RESULTS / "cp3"
SEEDS = (42, 43, 44, 45, 46)
TOP, MIN_GROUP = 30, 200


def face_table():
    """Лица с атрибутами и удобными группами."""
    idx = load_index()
    extra = ["split", "face_id", "yaw", "pitch", "roll", "face_L_std", "lr_asym", "sharp_lap", "noise_est", "jpeg_q",
             "mask_frac_of_bbox", "neighbor_any_1.3", "pose_ok"]
    idx = idx.merge(pd.read_parquet(RESULTS / "attributes.parquet", columns=extra), on=["split", "face_id"], how="left")
    side = np.maximum(idx["det_w"], idx["det_h"])          # размер по детектору: рамка разметки теснее у fake
    idx["g_size"] = pd.cut(side, [0, 64, 128, 256, 1e9], labels=["<64", "64-128", "128-256", ">=256"], right=False)
    idx["g_crop_px"] = pd.cut(208 / idx["zoom"], [0, 64, 96, 128, 192, 256, 384, 1e9], right=False,   # сторона входа в пикселях фото
                              labels=["<64", "64-96", "96-128", "128-192", "192-256", "256-384", ">=384"])
    idx["g_pose"] = idx["pose_bin"].astype(object).where(idx["pose_bin"].notna(), "поза не определена")
    idx["g_light"] = pd.cut(idx["face_L_mean"], [-1, 35, 50, 65, 101], labels=["тёмное <35", "35-50", "50-65", "светлое >65"])
    idx["g_faces"] = pd.cut(idx["n_faces_in_frame"], [0, 1, 3, 1e9], labels=["1", "2-3", "4+"])
    idx["g_neighbor"] = np.where(idx["neighbor_opp"] >= 0.2, "в кропе сосед с другой меткой", "нет такого соседа")
    idx["g_sharp"] = pd.qcut(idx["sharp_lap"], 4, labels=["размытое", "2", "3", "резкое"])
    return idx


GROUPS = ["g_size", "g_crop_px", "g_pose", "g_light", "g_faces", "g_neighbor", "g_sharp"]


def group_rows(g, seed, part, by_list=GROUPS):
    """Качество одного запуска на одном наборе по группам. g: лица со столбцами score и pred."""
    rows = []
    for by in by_list:
        for name, q in g.groupby(by, observed=True):
            n0, n1 = int((q.y_fake == 0).sum()), int((q.y_fake == 1).sum())
            row = {"seed": seed, "eval_set": part, "by": by[2:], "group": str(name), "n_real": n0, "n_fake": n1,
                   "fpr_calib": q.loc[q.y_fake == 0, "pred"].mean(), "tpr_calib": q.loc[q.y_fake == 1, "pred"].mean()}
            if min(n0, n1) >= MIN_GROUP:                      # на меньшем числе лиц AUC ненадёжен
                row["auc"] = basic(q.y_fake, q.score)["auc"]
            rows.append(row)
    return rows


# Кого сравниваем по размеру лица: имя -> (аугментация, обучающий набор)
VARIANTS = {"none": ("none", "fit"), "flip": ("flip", "fit"), "noise": ("noise", "fit"), "all": ("all", "fit"), "big": ("flip", "big"),
            "big_all": ("all", "big")}


def compare():
    """error_groups_all.csv: те же группы, что у базовой, для модели «все аугментации».
    size_compare.csv: крупные и остальные лица отдельно, для нескольких вариантов и всех видов порчи.
    Порог у каждого запуска свой, с чистой части calib."""
    idx = face_table()
    y = idx["y_fake"].to_numpy()
    big = np.where(208 / idx["zoom"] >= BIG, f">={BIG}", f"<{BIG}")
    groups, sizes = [], []
    for variant, (aug, train_set) in VARIANTS.items():
        for s in SEEDS:
            p = CP3 / f"scores_{run_name('align', aug, 1, s, train_set)}.parquet"
            if not p.exists():
                continue
            d = pd.read_parquet(p)
            thr = threshold(d, y)
            for (part, deg), q in d[d["part"].isin(["val", "test"])].groupby(["part", "degrade"]):
                sc = q["score"].to_numpy()
                if variant == "all" and deg == "clean":
                    groups += group_rows(idx.loc[q["row"]].assign(score=sc, pred=(sc > thr).astype(int)), s, part)
                yy, bb = y[q["row"]], big[q["row"]]
                for name, m in [("все", np.ones(len(q), bool)), (f"<{BIG}", bb == f"<{BIG}"), (f">={BIG}", bb == f">={BIG}")]:
                    b = basic(yy[m], sc[m])
                    sizes.append({"variant": variant, "seed": s, "eval_set": part, "degrade": deg, "crop_px": name,
                                  "n_real": int((yy[m] == 0).sum()), "n_fake": int((yy[m] == 1).sum()),
                                  "fpr_calib": (sc[m & (yy == 0)] > thr).mean(), "tpr_calib": (sc[m & (yy == 1)] > thr).mean(),
                                  "tpr1": b["tpr@1%"], "auc": b["auc"]})
    if groups:
        save(pd.DataFrame(groups), OUT / "error_groups_all.csv")
    r = pd.DataFrame(sizes)
    save(r, OUT / "size_compare.csv")
    print(r.groupby(["degrade", "eval_set", "crop_px", "variant"], sort=False)[["fpr_calib", "tpr_calib", "tpr1", "auc"]].mean().round(4).to_string())


def main():
    idx = face_table()
    y = idx["y_fake"].to_numpy()
    scores, thr, nb = {}, {}, []
    good = (idx["neighbor_opp"] < 0.2).to_numpy()
    for s in SEEDS:
        p = CP3 / f"scores_{run_name('align', 'flip', 1, s)}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            thr[s] = threshold(d, y)
            d = d[d["degrade"] == "clean"]
            nb += [metrics(d, y).assign(faces="все", seed=s), metrics(d[good[d["row"]]], y).assign(faces="без соседей", seed=s)]
            scores[s] = d[(d["degrade"] == "clean") & d["part"].isin(["val", "test"])].set_index("row")["score"]
    print("seed:", list(scores))

    nb = pd.concat(nb)
    nb.to_csv(OUT / "base_neighbors.csv", index=False)
    print(nb.groupby(["eval_set", "faces"])[["auc", "tpr1", "tpr_calib", "fpr_calib"]].mean().round(4))

    conf, groups = [], []
    for s, sc in scores.items():
        t = idx.loc[sc.index].assign(score=sc, pred=(sc > thr[s]).astype(int))
        for part, g in t.groupby("part"):
            c = {"tn": int(((g.y_fake == 0) & (g.pred == 0)).sum()), "fp": int(((g.y_fake == 0) & (g.pred == 1)).sum()),
                 "fn": int(((g.y_fake == 1) & (g.pred == 0)).sum()), "tp": int(((g.y_fake == 1) & (g.pred == 1)).sum())}
            conf.append({"seed": s, "eval_set": part, "threshold": thr[s], **c, "fpr": c["fp"] / (c["fp"] + c["tn"]),
                         "tpr": c["tp"] / (c["tp"] + c["fn"]), "precision": c["tp"] / (c["tp"] + c["fp"])})
            groups += group_rows(g, s, part)
    pd.DataFrame(conf).to_csv(OUT / "confusion.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "error_groups.csv", index=False)

    # Самые уверенные ошибки seed 42 и сколько из остальных запусков ошиблись на том же лице
    sc = scores[42]
    t = idx.loc[sc.index].assign(score=sc, margin=sc - thr[42])
    wrong = pd.DataFrame({s: (scores[s] > thr[s]).astype(int) != idx.loc[sc.index, "y_fake"] for s in scores})
    t["seeds_wrong"], t["seeds_total"] = wrong.sum(axis=1), wrong.shape[1]
    t["kind"] = np.select([(t.y_fake == 0) & (t.margin > 0), (t.y_fake == 1) & (t.margin <= 0)], ["fp", "fn"], "ok")
    t["threshold"] = thr[42]
    t.reset_index(names="row").to_parquet(OUT / "base_faces.parquet", index=False)
    e = t[t["kind"] != "ok"].assign(conf=lambda d: d["margin"].abs()).sort_values("conf", ascending=False)
    e["rank"] = e.groupby(["part", "kind"]).cumcount() + 1
    e = e.reset_index(names="row")
    e[e["rank"] <= TOP].sort_values(["part", "kind", "rank"]).to_parquet(OUT / "errors.parquet", index=False)
    e.to_parquet(CP3 / "errors_all.parquet", index=False)
    print(pd.DataFrame(conf).round(3).to_string())
    g = pd.DataFrame(groups)
    print(g.groupby(["eval_set", "by", "group"], sort=False)[["n_real", "n_fake", "fpr_calib", "tpr_calib", "auc"]].mean().round(3).to_string())


if __name__ == "__main__":
    compare() if "compare" in sys.argv else main()
