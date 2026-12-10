# Опыт 9: чужой экзамен DeepFakeFace (DFF). Модели обучены только на OpenForensics.
#
# DFF: 30 тыс. настоящих фото знаменитостей из IMDB-WIKI (wiki) и по 30 тыс. подделок на их основе:
#   insight     InsightFace, замена лица (вклейка, как в OpenForensics);
#   inpainting  Stable Diffusion Inpainting, дорисовка части фото;
#   text2img    Stable Diffusion 1.5, фото целиком по текстовому описанию.
# Имена файлов у частей совпадают, поэтому у каждой подделки есть «своё» настоящее фото.
#
# До оценки сравниваем классы по тому, что может подсказать ответ без лица: формат файла, качество JPEG,
# размер фото, размер лица, резкость. Рядом «читер»: бустинг только на этих свойствах.
# Экзамен считаем в двух видах: как есть и после одинакового пересжатия всех фото в JPEG 90.
# В итоговую таблицу идёт второй вид: он выравнивает сжатие (подделки JPEG 75, настоящие JPEG 80 и немного PNG).
# Подсказку размера он не убирает: все подделки 512x512, настоящие фото разного размера.
#
# Берём одинаковые N имён во всех четырёх частях (случайно, сид 42). На каждом фото самое крупное лицо,
# его выравниваем той же prep.py, что и OpenForensics. Точки ищем на исходном фото и для обоих видов
# берём одни и те же, поэтому виды отличаются только сжатием.
#
# Сеть видит только выровненный кроп лица, а не файл целиком. Поэтому у «читера» два набора: все свойства
# (так проверяют экзамен в статьях) и только свойства лица (размер, резкость, уверенность детектора).
#
# Таблицы:  results/cp3/dff_check.csv    сравнение классов по свойствам файла и лица
#           results/cp3/dff_cheater.csv  «читер» на этих свойствах (AUC, TPR при FPR 1%)
#           results/cp3/dff.csv          качество сетей (столбцы как в runs.csv, плюс version и доверит. интервалы)
#
# Запуск: .venv/bin/python -I src/dff.py files | cut | cheater | score
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep import OUT, VIEW, align_face, detect_faces  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DFF = ROOT / "data" / "deepfakeface"
CACHE = ROOT / "results" / "cache" / "cp3"
RES = ROOT / "results" / "cp3"
PARTS = ["wiki", "insight", "inpainting", "text2img"]
N = 5000
VERSIONS = ["as_is", "jpeg90"]
RUNS = [f"align_flip_100_{s}" for s in range(42, 47)] + [f"align_all_100_{s}" for s in range(42, 45)] \
    + [f"align_all_100_{s}_big" for s in range(42, 45)]

# Стандартная таблица квантования яркости JPEG (IJG): по ней оцениваем качество сжатия файла
STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)


def jpeg_quality(table):
    """Качество 1..100, при котором стандартная таблица IJG ближе всего к таблице файла (по сумме)."""
    best, err = -1, np.inf
    for q in range(1, 101):
        s = 5000 / q if q < 50 else 200 - 2 * q
        t = np.clip(np.floor((STD_LUMA * s + 50) / 100), 1, 255)
        e = abs(t.sum() - float(np.sum(table)))
        if e < err:
            best, err = q, e
    return best


def stems(part):
    return {p.stem: p for p in (DFF / part).glob("*/*") if p.is_file()}


def sample_names():
    common = set.intersection(*[set(stems(p)) for p in PARTS])
    rng = np.random.default_rng(42)
    return sorted(rng.choice(sorted(common), N, replace=False)), len(common)


def file_info(path):
    from PIL import Image
    with Image.open(path) as im:
        q = getattr(im, "quantization", None)
        return {"format": im.format, "width": im.size[0], "height": im.size[1], "mode": im.mode,
                "jpeg_q": jpeg_quality(q[0]) if q else -1, "file_kb": path.stat().st_size / 1024}


def run_files():
    names, n_common = sample_names()
    print(f"общих имён во всех частях: {n_common}, берём {N}")
    rows = []
    for part in PARTS:
        st = stems(part)
        for k, nm in enumerate(names):
            rows.append({"part": part, "name": nm, "path": str(st[nm].relative_to(DFF)), **file_info(st[nm])})
    df = pd.DataFrame(rows)
    df["y_fake"] = (df["part"] != "wiki").astype(int)
    df.to_parquet(CACHE / "dff_files.parquet")
    print(df.groupby("part").agg(png=("format", lambda f: (f == "PNG").mean()), q=("jpeg_q", "median"),
                                 w=("width", "median"), h=("height", "median"), kb=("file_kb", "median")))


def sharpness(crop):
    a = (OUT - VIEW) // 2
    g = cv2.cvtColor(np.ascontiguousarray(crop[a:a + VIEW, a:a + VIEW]), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def cut_one(path):
    bgr = cv2.imread(str(DFF / path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    faces = detect_faces(rgb)
    if not faces:
        return None
    f = max(faces, key=lambda d: d["box"][2] * d["box"][3])
    crop, info = align_face(rgb, f["points"])
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    crop90, _ = align_face(cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), f["points"])
    meta = {"n_faces": len(faces), "det_score": float(f["det_score"]),
            "face_side": float(np.sqrt(f["box"][2] * f["box"][3])), "zoom": info["zoom"],
            "sharp": sharpness(crop), "sharp90": sharpness(crop90), "kb90": len(buf) / 1024}
    return crop, crop90, meta


def run_cut():
    df = pd.read_parquet(CACHE / "dff_files.parquet")
    arr = {v: np.lib.format.open_memmap(CACHE / f"crops_dff_{v}.npy", "w+", np.uint8, (len(df), OUT, OUT, 3))
           for v in VERSIONS}
    metas = []
    with ProcessPoolExecutor(8) as ex:
        for i, res in enumerate(ex.map(cut_one, df["path"], chunksize=32)):
            if res is None:
                metas.append({"found": False})
                continue
            arr["as_is"][i], arr["jpeg90"][i], m = res
            metas.append({"found": True, **m})
            if i % 2000 == 0:
                print(i, flush=True)
    for a in arr.values():
        a.flush()
    df = pd.concat([df, pd.DataFrame(metas)], axis=1)
    df.to_parquet(CACHE / "dff_files.parquet")
    print(df.groupby("part")["found"].mean())


def run_check():
    df = pd.read_parquet(CACHE / "dff_files.parquet")
    g = df.groupby("part", sort=False)
    out = pd.DataFrame({
        "n": g.size(), "share_png": g["format"].apply(lambda f: (f == "PNG").mean()),
        "jpeg_q_median": g["jpeg_q"].median(), "width_median": g["width"].median(), "height_median": g["height"].median(),
        "share_512x512": g.apply(lambda d: ((d["width"] == 512) & (d["height"] == 512)).mean(), include_groups=False),
        "file_kb_median": g["file_kb"].median(), "face_found": g["found"].mean(),
        "face_side_median": g["face_side"].median(), "sharp_median": g["sharp"].median(),
        "sharp90_median": g["sharp90"].median(), "kb90_median": g["kb90"].median(), "n_faces_mean": g["n_faces"].mean()})
    out.reset_index().to_csv(RES / "dff_check.csv", index=False)
    print(out.round(3).T.to_string())


CHEAT = {"as_is": ["is_png", "jpeg_q", "width", "height", "file_kb", "face_side", "sharp", "det_score"],
         "jpeg90": ["width", "height", "kb90", "face_side", "sharp90", "det_score"]}


def run_cheater():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from of_metrics import basic
    df = pd.read_parquet(CACHE / "dff_files.parquet")
    df = df[df["found"]].copy()
    df["is_png"] = (df["format"] == "PNG").astype(int)
    rows = []
    for fake in PARTS[1:]:
        d = df[df["part"].isin(["wiki", fake])].reset_index(drop=True)
        y, grp = d["y_fake"].to_numpy(), d["name"].to_numpy()
        for version, cols in CHEAT.items():
            face = ["face_side", "sharp" if version == "as_is" else "sharp90", "det_score"]
            for name, feats in [(c, [c]) for c in cols] + [("all", cols), ("face_only", face)]:
                s = np.zeros(len(d))
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(d, y, grp):
                    m = HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(d.loc[tr, feats], y[tr])
                    s[te] = m.predict_proba(d.loc[te, feats])[:, 1]
                b = basic(y, s)
                rows.append({"eval_set": f"dff_{fake}", "version": version,
                             "features": name,
                             "auc": b["auc"], "tpr1": b["tpr@1%"], "eer": b["eer"], "n_real": int((y == 0).sum()),
                             "n_fake": int(y.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "dff_cheater.csv", index=False)
    print(out[out["features"].isin(["all", "face_only", "width"])].round(3).to_string())


def run_score():
    import torch
    import torchvision
    from of_baseline import device
    from cp3_net import Crops, predict, load_index
    from cp3_collect import threshold
    from of_metrics import basic, boot_ci, tpr_at_fpr
    df = pd.read_parquet(CACHE / "dff_files.parquet")
    keep = np.flatnonzero(df["found"].to_numpy())
    y_of = load_index()["y_fake"].to_numpy()
    dev = device()
    rows, scores = [], []
    for run in RUNS:
        net = torchvision.models.resnet18(weights=None)
        net.fc = torch.nn.Linear(512, 1)
        net.load_state_dict(torch.load(CACHE / f"net_{run}.pt", map_location="cpu"))
        net = net.to(dev)
        thr = threshold(pd.read_parquet(CACHE / f"scores_{run}.parquet"), y_of)
        parts = run.split("_")                      # align_<aug>_100_<seed>[_big]
        aug, seed = parts[1], int(parts[3])
        model = "resnet18_big" if run.endswith("_big") else "resnet18"
        for version in VERSIONS:
            crops = np.load(CACHE / f"crops_dff_{version}.npy", mmap_mode="r")
            s = np.full(len(df), np.nan)
            s[keep] = predict(net, crops, keep, dev)
            scores.append(pd.DataFrame({"row": keep, "run": run, "version": version, "score": s[keep]}))
            for fake in PARTS[1:]:
                m = df["part"].isin(["wiki", fake]).to_numpy() & df["found"].to_numpy()
                yy, sc, grp = df["y_fake"].to_numpy()[m], s[m], df["name"].to_numpy()[m]
                b = basic(yy, sc)
                # пары: подделка выше своего настоящего фото (только имена, где лицо нашлось в обоих)
                pr = pd.DataFrame({"name": grp, "y": yy, "s": sc}).pivot_table(index="name", columns="y", values="s").dropna()
                row = {"exp": "dff", "model": model, "features": "image", "crop": "align", "aug": aug,
                       "train_frac": 1.0, "n_train": np.nan, "seed": seed, "eval_set": f"dff_{fake}",
                       "degrade": "clean", "version": version, "auc": b["auc"], "tpr1": b["tpr@1%"],
                       "tpr_calib": (sc[yy == 1] > thr).mean(), "fpr_calib": (sc[yy == 0] > thr).mean(),
                       "eer": b["eer"], "pair_fake_higher": float((pr[1] > pr[0]).mean()),
                       "n_real": int((yy == 0).sum()), "n_fake": int(yy.sum())}
                if seed == 42:
                    row["auc_lo"], row["auc_hi"] = boot_ci(yy, sc, grp)
                    row["tpr1_lo"], row["tpr1_hi"] = boot_ci(yy, sc, grp, fn=tpr_at_fpr)
                rows.append(row)
        print(run, "готово", flush=True)
    pd.concat(scores).to_parquet(CACHE / "dff_scores.parquet")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "dff.tmp", index=False)
    (RES / "dff.tmp").replace(RES / "dff.csv")
    print(out.groupby(["version", "eval_set", "model", "aug"])[["auc", "tpr1", "fpr_calib", "tpr_calib", "pair_fake_higher"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    step = sys.argv[1]
    {"files": run_files, "cut": run_cut, "check": run_check, "cheater": run_cheater, "score": run_score}[step]()
