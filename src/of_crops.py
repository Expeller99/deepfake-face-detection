# Шаг 14 плана EDA: кэш кропов лиц для бейзлайнов (FFT + LR и ResNet-18).
#
# Для каждого выбранного лица режем ДВА кропа из одного декодированного кадра:
#   det: квадрат вокруг рамки детектора YuNet (одинаковая процедура для real и fake);
#   ann: квадрат вокруг рамки разметки (рамка fake туже рамки real, шаг 3.4 части 1).
# Кроп x1,6, 256x256 px, uint8 RGB, без пересжатия. Центральные 208 px = обычный кроп x1,3
# (256 * 1,3 / 1,6 = 208), запас по краям нужен для аугментации «случайный масштаб кропа».
#
# Выборка (только «чистые» лица: без противоречивой и двойной разметки, >= 32 px, без чужого
# лица другой метки в кропе x1,3, найдены детектором):
#   Train: 10 000 real + 10 000 fake, затем деление по source_id на fit (85%) и holdout (15%);
#   Val: все чистые лица; Test-Dev: случайные исходные фото, пока не наберётся ~12 000 лиц.
#
# Запуск: .venv/bin/python src/of_crops.py   (~2-3 минуты на 12 ядрах, ~18 ГБ на диске)
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import CACHE, RESULTS, SEED, SPLITS, load_all, read_rgb, crop_face  # noqa: E402
from of_dedup import iou  # noqa: E402

SCALE, OUT = 1.6, 256
N_TRAIN_PER_CLASS, N_TEST_DEV, HOLDOUT_FRAC = 10_000, 12_000, 0.15


def match_detector(faces, det):
    """Каждому размеченному лицу ставим рамку YuNet с максимальным IoU (если IoU >= 0,3).
    Если одна находка досталась двум лицам, оба лица теряют рамку (неоднозначно)."""
    det = det[det["det_score"] >= 0.6].reset_index(drop=True)
    by_frame = {k: g for k, g in det.groupby(["split", "image_id"])}
    best_idx, best_iou = [], []
    for r in faces[["split", "image_id", "x", "y", "w", "h"]].itertuples(index=False):
        g = by_frame.get((r.split, r.image_id))
        if g is None:
            best_idx.append(-1); best_iou.append(0.0); continue
        ious = [iou((r.x, r.y, r.w, r.h), b) for b in g[["det_x", "det_y", "det_w", "det_h"]].to_numpy(float)]
        k = int(np.argmax(ious))
        best_idx.append(int(g.index[k])); best_iou.append(float(ious[k]))
    out = pd.DataFrame({"det_idx": best_idx, "det_iou": best_iou}, index=faces.index)
    out.loc[out["det_iou"] < 0.3, "det_idx"] = -1
    shared = out["det_idx"].duplicated(keep=False) & (out["det_idx"] >= 0)
    out.loc[shared, "det_idx"] = -1
    boxes = det.reindex(out["det_idx"].to_numpy())[["det_x", "det_y", "det_w", "det_h"]].to_numpy()
    out[["det_x", "det_y", "det_w", "det_h"]] = boxes
    return out


def select_faces(df):
    rng = np.random.default_rng(SEED)
    clean = (~df["ann_conflict"] & ~df["ann_double"] & ~df["neighbor_opposite_1.3"]
             & (df["face_side_px"] >= 32) & (df["det_idx"] >= 0))
    c = df[clean]
    parts = []
    # Train: поровну real и fake, потом деление по исходным фото (source_id)
    tr = c[c["split"] == "Train"]
    tr = pd.concat([tr[tr["label"] == lab].sample(N_TRAIN_PER_CLASS, random_state=SEED) for lab in ["real", "fake"]])
    src = tr["source_id"].unique()
    hold = set(rng.choice(src, int(len(src) * HOLDOUT_FRAC), replace=False))
    tr = tr.assign(part=np.where(tr["source_id"].isin(hold), "holdout", "fit"))
    parts.append(tr)
    # Val целиком
    parts.append(c[c["split"] == "Val"].assign(part="val"))
    # Test-Dev: берём исходные фото в случайном порядке, все их лица, пока не наберём N_TEST_DEV
    td = c[c["split"] == "Test-Dev"]
    order = rng.permutation(td["source_id"].unique())
    sizes = td.groupby("source_id").size().reindex(order)
    keep = sizes.index[sizes.cumsum() <= N_TEST_DEV]
    parts.append(td[td["source_id"].isin(keep)].assign(part="test"))
    return pd.concat(parts).sort_values(["split", "image_id", "face_id"]).reset_index(drop=True)


def crop_frame(job):
    path, rows = job
    img = read_rgb(path)
    out = []
    for x, y, w, h, dx, dy, dw, dh in rows:
        out.append((crop_face(img, dx, dy, dw, dh, SCALE, OUT), crop_face(img, x, y, w, h, SCALE, OUT)))
    return out


def main():
    frames, _ = load_all()
    df = pd.read_parquet(RESULTS / "attributes.parquet")
    det = pd.concat([pd.read_parquet(CACHE / f"yunet_frames_{s}.parquet").assign(split=s) for s in SPLITS], ignore_index=True)
    df = df.join(match_detector(df, det))
    sel = select_faces(df)
    sel = sel.merge(frames[["split", "image_id", "path"]], on=["split", "image_id"], how="left")
    print(sel.groupby(["part", "label"]).size().unstack())

    n = len(sel)
    mm = {k: np.lib.format.open_memmap(CACHE / f"crops_{k}.npy", mode="w+", dtype=np.uint8, shape=(n, OUT, OUT, 3))
          for k in ["det", "ann"]}
    groups = list(sel.groupby(["split", "image_id"], sort=False))
    jobs = [(g["path"].iloc[0], g[["x", "y", "w", "h", "det_x", "det_y", "det_w", "det_h"]].to_numpy(float).tolist())
            for _, g in groups]
    pos = 0
    with ProcessPoolExecutor(12) as ex:
        for i, res in enumerate(ex.map(crop_frame, jobs, chunksize=8)):
            for d_crop, a_crop in res:
                mm["det"][pos], mm["ann"][pos] = d_crop, a_crop
                pos += 1
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)} кадров", flush=True)
    assert pos == n
    for m in mm.values():
        m.flush()
    keep = ["split", "part", "face_id", "image_id", "label", "y_fake", "source_id", "face_src_id", "x", "y", "w", "h",
            "det_x", "det_y", "det_w", "det_h", "det_iou", "width", "height", "face_side_px", "size_bin", "pose_bin",
            "abs_yaw", "face_L_mean", "n_faces_in_frame", "frame_type", "in_mixed"]
    sel[keep].to_parquet(CACHE / "crops_index.parquet", index=False)
    print("готово:", n, "лиц")


if __name__ == "__main__":
    main()
