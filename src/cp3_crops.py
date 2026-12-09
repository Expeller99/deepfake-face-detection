# Чекпойнт 3, шаг А: кэш выровненных лиц OpenForensics (src/prep.py).
#
# Лица те же, что в октябре (crops_index.parquet: fit, holdout, val, test), в том же порядке,
# плюс новая часть calib из Train: 5 тыс. real и 5 тыс. fake с исходных фото, которых нет
# ни в fit, ни в holdout. По calib выбирается порог.
#
#   results/cache/cp3/index.parquet         строка = лицо (строки 0..45598 как в октябре, дальше calib)
#   results/cache/cp3/crops_align.npy       новая нарезка, все лица
#   results/cache/cp3/crops_det_calib.npy   старая нарезка для calib (чтобы сравнить способы честно)
#
# Столбец neighbor_opp: какая доля рамки соседа с ДРУГОЙ меткой попала в центр 208 px (0..1).
# Флаг neighbor_opposite_1.3 из EDA считался для кропа по разметке, а новый кроп повёрнут и чуть шире.
#
# Запуск: .venv/bin/python src/cp3_crops.py            (нарезка, 3,5 минуты)
#         .venv/bin/python src/cp3_crops.py neighbors  (только столбец neighbor_opp)
#         .venv/bin/python src/cp3_crops.py pairs      (лица Train в двух версиях, запас для будущих опытов:
#                                                       pairs_index.parquet и crops_pairs.npy)
#         .venv/bin/python src/cp3_crops.py big        (крупные настоящие лица Train, которых нет в fit:
#                                                       big_index.parquet и crops_big.npy)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import CACHE, IMAGES, RESULTS, SEED, SPLITS, crop_face, load_all, read_rgb  # noqa: E402
from of_crops import match_detector  # noqa: E402
from of_dedup import iou  # noqa: E402
from prep import OUT, VIEW, align_face, detect_faces, fit_similarity, POINT_NAMES  # noqa: E402

CP3 = CACHE / "cp3"
N_CALIB = 5_000                # на класс


def clean_faces():
    """Все лица с рамкой детектора и флагами чистоты (правила из EDA, как в of_crops.py)."""
    df = pd.read_parquet(RESULTS / "attributes.parquet")
    det = pd.concat([pd.read_parquet(CACHE / f"yunet_frames_{s}.parquet").assign(split=s) for s in SPLITS],
                    ignore_index=True)
    df = df.join(match_detector(df, det))
    df["clean"] = (~df["ann_conflict"] & ~df["ann_double"] & ~df["neighbor_opposite_1.3"] & (df["face_side_px"] >= 32))
    return df


def build_index():
    old = pd.read_parquet(CACHE / "crops_index.parquet")
    df = clean_faces()
    # Сколько чистых лиц теряем из-за детектора: должно быть поровну по классам
    lost = (df[df["clean"]].assign(lost=lambda d: d["det_idx"] < 0).groupby(["split", "label"])["lost"]
            .agg(["size", "sum", "mean"]).reset_index())
    lost.columns = ["split", "label", "n_clean", "n_lost", "share_lost"]
    lost.to_csv(RESULTS / "cp3" / "align_lost.csv", index=False)
    print(lost)

    used = set(old["source_id"])
    c = df[df["clean"] & (df["det_idx"] >= 0) & (df["split"] == "Train") & ~df["source_id"].isin(used)]
    print("лиц Train на свободных исходных фото:", c["label"].value_counts().to_dict())
    cal = pd.concat([c[c["label"] == lab].sample(N_CALIB, random_state=SEED) for lab in ["real", "fake"]])
    cal = cal.assign(part="calib").sort_values(["split", "image_id", "face_id"])
    idx = pd.concat([old, cal[old.columns]], ignore_index=True)
    frames, _ = load_all()
    name = frames.set_index(["split", "image_id"])["path"]
    idx["file"] = [Path(p).name for p in name.reindex(pd.MultiIndex.from_frame(idx[["split", "image_id"]]))]
    return idx


def cut_frame(job):
    """Один кадр: заново ищем лица (нужны точки) и берём то, чья рамка совпала с октябрьской."""
    path, rows = job
    img = read_rgb(path)
    found = detect_faces(img)
    out = []
    for dx, dy, dw, dh, need_old in rows:
        ious = [iou((dx, dy, dw, dh), f["box"]) for f in found]
        k = int(np.argmax(ious)) if ious else -1
        if k < 0 or ious[k] < 0.5:
            out.append(None)
            continue
        crop, info = align_face(img, found[k]["points"])
        info.update(det_score=found[k]["det_score"], box_iou=ious[k])
        info.update({f"{n}_{a}": v for n, p in zip(POINT_NAMES, found[k]["points"]) for a, v in zip("xy", p)})
        out.append((crop, crop_face(img, dx, dy, dw, dh, 1.6, OUT) if need_old else None, info))
    return out


def add_neighbors():
    """Рамку соседа покрываем сеткой 15x15 точек, переводим в кроп и считаем, сколько попало в центр."""
    idx = pd.read_parquet(CP3 / "index.parquet")
    ann = pd.read_parquet(RESULTS / "attributes.parquet", columns=["split", "image_id", "face_id", "y_fake", "x", "y", "w", "h"])
    by_frame = dict(list(ann.groupby(["split", "image_id"])))
    pts = idx[[f"{n}_{a}" for n in POINT_NAMES for a in "xy"]].to_numpy(float).reshape(-1, 5, 2)
    lo, hi = (OUT - VIEW) / 2, (OUT + VIEW) / 2
    gx, gy = [v.ravel() for v in np.meshgrid((np.arange(15) + 0.5) / 15, (np.arange(15) + 0.5) / 15)]
    share = np.zeros(len(idx))
    for i, r in enumerate(idx[["split", "image_id", "y_fake"]].itertuples(index=False)):
        g = by_frame[(r.split, r.image_id)]
        g = g[g["y_fake"] != r.y_fake]
        if len(g) == 0:
            continue
        M = fit_similarity(pts[i])[0]
        for x, y, w, h in g[["x", "y", "w", "h"]].to_numpy(float):
            q = M @ np.stack([x + gx * w, y + gy * h, np.ones_like(gx)])
            share[i] = max(share[i], ((q >= lo) & (q < hi)).all(0).mean())
    idx["neighbor_opp"] = share
    tmp = CP3 / "index_tmp.parquet"
    idx.to_parquet(tmp, index=False)
    tmp.replace(CP3 / "index.parquet")            # подмена целиком: читающие процессы не увидят полфайла
    print((idx["neighbor_opp"] >= 0.2).groupby([idx["part"], idx["label"]]).agg(["sum", "mean"]).round(4))


def free_train_faces(idx):
    """Чистые лица Train (те же правила, что у fit) без исходных фото holdout и calib."""
    df = clean_faces()
    taken = set(idx.loc[idx["part"].isin(["holdout", "calib"]), "source_id"])
    c = df[df["clean"] & (df["det_idx"] >= 0) & (df["split"] == "Train") & ~df["source_id"].isin(taken)]
    assert not set(c["source_id"]) & set(idx.loc[idx["part"] != "fit", "source_id"])
    return c


def cut_extra(c, idx, name):
    """Нарезает дополнительные лица Train. Возвращает таблицу и кропы в том же порядке."""
    c = c.assign(part=name).sort_values(["image_id", "face_id"]).reset_index(drop=True)
    frames, _ = load_all()
    path = frames[frames["split"] == "Train"].set_index("image_id")["path"]
    c["file"] = [Path(path[k]).name for k in c["image_id"]]
    c = c[[k for k in idx.columns if k in c.columns]]
    jobs, where = [], []
    for _, g in c.groupby("image_id", sort=False):
        jobs.append((str(IMAGES / "Train" / g["file"].iloc[0]),
                     [(*r, False) for r in g[["det_x", "det_y", "det_w", "det_h"]].to_numpy(float)]))
        where.append(g.index)
    info, crops = [None] * len(c), np.zeros((len(c), OUT, OUT, 3), np.uint8)
    with ProcessPoolExecutor(3) as ex:             # немного ядер: рядом идёт обучение сети
        for rows, res in zip(where, ex.map(cut_frame, jobs, chunksize=8)):
            for r, item in zip(rows, res):
                crops[r], info[r] = item[0], item[2]
    return c.join(pd.DataFrame(info)).assign(align_ok=True), crops


def build_big():
    """Крупные настоящие лица Train (сторона кропа от 256 px), которых ещё нет в fit."""
    idx = pd.read_parquet(CP3 / "index.parquet")
    c = free_train_faces(idx)
    have = set(idx.loc[idx["split"] == "Train", "face_id"])
    # сторона кропа известна только после поиска точек, поэтому сначала берём с запасом по рамке детектора
    c = c[(c["label"] == "real") & (np.maximum(c["det_w"], c["det_h"]) >= 120) & ~c["face_id"].isin(have)]
    c, crops = cut_extra(c, idx, "big")
    keep = (208 / c["zoom"] >= 256).to_numpy()
    side = np.maximum(c["det_w"], c["det_h"])
    print("наименьшая рамка среди взятых:", round(side[keep].min()), "px (искали от 120)")
    c[keep].reset_index(drop=True).to_parquet(CP3 / "big_index.parquet", index=False)
    np.save(CP3 / "crops_big.npy", crops[keep])
    f = idx[(idx["part"] == "fit") & (208 / idx["zoom"] >= 256)]
    print("крупных в fit:", f["label"].value_counts().to_dict(), "добавлено настоящих:", int(keep.sum()))


def build_pairs():
    """Лица Train, у которых есть и оригинал, и подделка."""
    idx = pd.read_parquet(CP3 / "index.parquet")
    c = free_train_faces(idx)
    c = c.drop_duplicates(["face_src_id", "label"])                         # ровно одна копия каждого вида
    c = c[c.groupby("face_src_id")["label"].transform("nunique") == 2]
    c, crops = cut_extra(c, idx, "pairs")
    np.save(CP3 / "crops_pairs.npy", crops)
    c.to_parquet(CP3 / "pairs_index.parquet", index=False)
    print("лиц:", len(c), c["label"].value_counts().to_dict(), "пар:", c["face_src_id"].nunique(), "минимум совпадения рамок:", c["box_iou"].min())


def main():
    CP3.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cp3").mkdir(exist_ok=True)
    idx = build_index()
    print(idx.groupby(["part", "label"]).size().unstack())
    n, n_old = len(idx), int((idx["part"] != "calib").sum())
    new = np.lib.format.open_memmap(CP3 / "crops_align.npy", mode="w+", dtype=np.uint8, shape=(n, OUT, OUT, 3))
    old_cal = np.lib.format.open_memmap(CP3 / "crops_det_calib.npy", mode="w+", dtype=np.uint8,
                                        shape=(n - n_old, OUT, OUT, 3))
    jobs, where = [], []
    for (split, _), g in idx.groupby(["split", "image_id"], sort=False):
        jobs.append((str(IMAGES / split / g["file"].iloc[0]),
                     [(*r, p == "calib") for r, p in zip(g[["det_x", "det_y", "det_w", "det_h"]].to_numpy(float), g["part"])]))
        where.append(g.index.to_numpy())
    info = [None] * n
    with ProcessPoolExecutor(12) as ex:
        for i, (rows, res) in enumerate(zip(where, ex.map(cut_frame, jobs, chunksize=8))):
            for r, item in zip(rows, res):
                if item is None:
                    info[r] = {}
                    continue
                new[r], info[r] = item[0], item[2]
                if item[1] is not None:
                    old_cal[r - n_old] = item[1]
            if i % 4000 == 0:
                print(f"{i}/{len(jobs)} кадров", flush=True)
    new.flush(); old_cal.flush()
    idx = idx.join(pd.DataFrame(info))
    idx["align_ok"] = idx["zoom"].notna()
    idx.to_parquet(CP3 / "index.parquet", index=False)
    print("готово:", n, "лиц, не нашлись повторно:", int((~idx["align_ok"]).sum()))
    add_neighbors()


if __name__ == "__main__":
    {"neighbors": add_neighbors, "pairs": build_pairs, "big": build_big}.get(sys.argv[-1], main)()
