# Чекпойнт 3: дообучение ResNet-18 на кэше лиц (шаги А, Б, В, Д).
#
# Рецепт октябрьский (of_baseline.py): веса ImageNet, учатся layer4 и новый выход, AdamW 3e-4 / 1e-3,
# weight decay 1e-4, батч 128, косинус. Отличия от октября:
#   * длина обучения задана в шагах: 6 отрезков по 133 шага = 6 эпох полного набора. На 10% данных
#     столько же шагов, иначе кривая обучения мерила бы ещё и недоученность;
#   * неполный последний батч (4 лица) выброшен: BatchNorm на 4 лицах шумит перед самой проверкой;
#   * порог выбирается по отдельной части calib, эпоха по AUC на holdout.
#
# Запуск: .venv/bin/python src/cp3_net.py align base curve aug big   (готовые запуски пропускаются)
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import CACHE  # noqa: E402
from of_baseline import FULL, INP, MEAN, STD, VIEW, color_jitter, jpeg, resize, resnet, device  # noqa: E402

CP3 = CACHE / "cp3"
BS, EPOCHS, STEPS = 128, 6, 133                 # 133 полных батча = одна эпоха 17 028 лиц
DEGRADE = ["clean", "jpeg50", "down50", "blur", "noise"]
BIG = 256                                        # «крупное лицо»: сторона кропа x1,3 от 256 px фото
BLUR_TEST, NOISE_TEST = 1.5, 10                  # сигма размытия (px при кропе 208) и шума (из 255)

# Аугментации: каждая отдельно, «flip» = базовая модель, «all» = все вместе
AUGS = {
    "none":  {},
    "flip":  dict(flip=True),
    "jpeg":  dict(jpeg=True),     # p = 0,5, качество 30..95
    "scale": dict(scale=True),    # запас кропа x1,2..x1,6 вместо x1,3 и сдвиг до 8 px
    "blur":  dict(blur=True),     # p = 0,5: размытие сигма 0,5..1,5 или уменьшение до 35..70%
    "noise": dict(noise=True),    # p = 0,5: гауссов шум сигма 2..12
    "color": dict(color=True),    # p = 0,8: яркость, контраст, насыщенность +-40%, оттенок
    "all":   dict(flip=True, jpeg=True, scale=True, blur=True, noise=True, color=True),
}


def load_index():
    return pd.read_parquet(CP3 / "index.parquet")


class Crops:
    """Кропы нужной нарезки по номеру строки index.parquet: align (новая) или det (октябрьская)."""

    def __init__(self, kind):
        if kind == "align":                        # после основного кэша идут добавленные крупные лица
            files = [p for p in (CP3 / "crops_align.npy", CP3 / "crops_big.npy") if p.exists()]
            self.parts = [np.load(p, mmap_mode="r") for p in files]
        else:
            self.parts = [np.load(CACHE / "crops_det.npy", mmap_mode="r"),
                          np.load(CP3 / "crops_det_calib.npy", mmap_mode="r")]

    def __getitem__(self, i):
        n = len(self.parts[0])
        return self.parts[0][i] if i < n else self.parts[1][i - n]


def add_noise(img, sigma, rng):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def make_view(img, aug, rng, degrade="clean", inp=INP):
    """Кроп x1,6 (256 px) -> вход сети. Порядок как в жизни: кадр, размытие, шум камеры, сжатие."""
    side, x0, y0 = VIEW, (FULL - VIEW) // 2, (FULL - VIEW) // 2
    if aug.get("scale"):
        side = int(round(FULL * rng.uniform(1.2, 1.6) / 1.6))
        x0, y0 = np.clip((FULL - side) // 2 + rng.integers(-8, 9, 2), 0, FULL - side)
    v = np.ascontiguousarray(img[y0:y0 + side, x0:x0 + side])
    # порча проверочных кропов
    if degrade == "jpeg50":
        v = jpeg(v, 50)
    elif degrade == "down50":
        v = resize(v, side // 2)
    elif degrade == "blur":
        v = cv2.GaussianBlur(v, (0, 0), BLUR_TEST)
    elif degrade == "noise":
        v = add_noise(v, NOISE_TEST, rng)
    # аугментации при обучении
    if aug.get("blur") and rng.random() < 0.5:
        if rng.random() < 0.5:
            v = cv2.GaussianBlur(v, (0, 0), rng.uniform(0.5, 1.5))
        else:
            v = resize(v, int(side * rng.uniform(0.35, 0.7)))
    if aug.get("noise") and rng.random() < 0.5:
        v = add_noise(v, rng.uniform(2, 12), rng)
    if aug.get("jpeg") and rng.random() < 0.5:
        v = jpeg(np.ascontiguousarray(v), rng.integers(30, 96))
    v = resize(v, inp)
    if aug.get("flip") and rng.random() < 0.5:
        v = v[:, ::-1]
    if aug.get("color") and rng.random() < 0.8:
        v = color_jitter(np.ascontiguousarray(v), rng)
    return np.ascontiguousarray(v)


def batches(crops, rows, aug=None, degrade="clean", seed=0):
    """Батчи uint8 в порядке rows (список массивов номеров строк). Собирает пул потоков, 3 батча впрок."""
    aug = aug or {}

    def item(args):
        step, k, r = args
        return make_view(crops[r], aug, np.random.default_rng((seed, step, k)), degrade)

    with ThreadPoolExecutor(10) as ex:
        queue = []
        for step, chunk in enumerate(rows):
            queue.append((chunk, ex.map(item, [(step, k, r) for k, r in enumerate(chunk)])))
            if len(queue) > 3:
                c, res = queue.pop(0)
                yield c, np.stack(list(res))
        for c, res in queue:
            yield c, np.stack(list(res))


def to_input(x, dev):
    """uint8 NHWC -> нормализованный float NCHW на видеокарте."""
    import torch
    x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


def predict(model, crops, rows, dev, degrade="clean"):
    import torch
    model.eval()
    chunks = [rows[s:s + 256] for s in range(0, len(rows), 256)]
    with torch.no_grad():
        # логит, а не вероятность: у уверенных ответов вероятность округляется до 1 и порядок теряется
        return np.concatenate([model(to_input(x, dev)).squeeze(1).cpu().numpy()
                               for _, x in batches(crops, chunks, degrade=degrade)])


def subset(fit, frac, seed):
    """Доля обучающей части: исходные фото в случайном порядке (свой у каждого seed), из каждого
    класса берём первые frac лиц. Поэтому 10% входят в 25%, 25% в 50%, а классы поровну."""
    if frac >= 1:
        return fit.index.to_numpy()
    src = np.random.default_rng((seed, 777)).permutation(fit["source_id"].unique())
    rank = pd.Series(np.arange(len(src)), index=src)
    f = fit.assign(rank=fit["source_id"].map(rank)).sort_values(["rank", "face_id"])
    return np.concatenate([f.index[f["y_fake"] == c][:int(round(frac * (f["y_fake"] == c).sum()))] for c in (0, 1)])


def big_set(idx, seed):
    """Все крупные настоящие лица Train (сторона кропа от 256 px) и столько же крупных подделок из fit,
    остальное случайные лица fit помельче. Классы поровну, объём почти как у базовой модели."""
    rng = np.random.default_rng((seed, 888))
    big = 208 / idx["zoom"] >= BIG
    fit = idx["part"] == "fit"
    pick = lambda m, n: rng.choice(idx.index[m], n, replace=False)
    real_big = idx.index[(fit | (idx["part"] == "big")) & big & (idx["y_fake"] == 0)].to_numpy()
    small = [fit & ~big & (idx["y_fake"] == c) for c in (0, 1)]
    n_small = min(int(fit.sum()) // 2 - len(real_big), *[int(m.sum()) for m in small])
    return np.concatenate([real_big, pick(fit & big & (idx["y_fake"] == 1), len(real_big)),
                           pick(small[0], n_small), pick(small[1], n_small)])


def run_name(crop, aug, frac, seed, train_set="fit"):
    tail = "" if train_set == "fit" else f"_{train_set}"
    return f"{crop}_{aug}_{int(round(frac * 100))}_{seed}{tail}"


def train(crop, aug_name, frac, seed, degrades, train_set="fit"):
    """train_set: fit = обычная обучающая часть; big = то же число лиц, но крупных настоящих больше."""
    import torch
    from sklearn.metrics import roc_auc_score
    name = run_name(crop, aug_name, frac, seed, train_set)
    if (CP3 / f"scores_{name}.parquet").exists():
        print(name, "уже есть"); return
    t_start = time.time()
    torch.manual_seed(seed)
    idx = load_index()
    idx = idx[idx["align_ok"]]                     # одни и те же лица для обеих нарезок
    if train_set == "big":                         # добавленные лица идут сразу после основного индекса
        idx = pd.concat([idx, pd.read_parquet(CP3 / "big_index.parquet")], ignore_index=True)
    y = idx["y_fake"]
    crops, dev = Crops(crop), device()
    if train_set == "big":
        fit = big_set(idx, seed)
    else:
        fit = subset(idx[idx["part"] == "fit"], frac, seed)
    hold = idx.index[idx["part"] == "holdout"].to_numpy()

    model = resnet()
    model.fc = torch.nn.Linear(512, 1)
    for n, p in model.named_parameters():          # учим только последний блок и выход
        p.requires_grad = n.startswith(("layer4", "fc"))
    model = model.to(dev)
    opt = torch.optim.AdamW([{"params": model.layer4.parameters(), "lr": 3e-4},
                             {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    # Порядок лиц на всё обучение: перемешиваем выборку столько раз, сколько нужно, режем на батчи
    rng = np.random.default_rng((seed, 1))
    order = []
    while len(order) < EPOCHS * STEPS:
        p = rng.permutation(fit)
        order += [p[s:s + BS] for s in range(0, len(p) - BS + 1, BS)]
    order = order[:EPOCHS * STEPS]

    best, log, tot, t0 = (-1, None, 0), [], 0.0, time.time()
    for step, (rows, x) in enumerate(batches(crops, order, AUGS[aug_name], seed=seed), 1):
        if step % STEPS == 1:
            model.train()
            for m in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
                m.eval()                           # замороженные слои: статистики BatchNorm не трогаем
        yb = torch.tensor(y.loc[rows].to_numpy(np.float32), device=dev)
        loss = loss_fn(model(to_input(x, dev)).squeeze(1), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item()
        if step % STEPS == 0:
            s = predict(model, crops, hold, dev)
            auc = roc_auc_score(y.loc[hold], s)
            hl = float(np.mean(np.logaddexp(0, np.where(y.loc[hold] == 1, -s, s))))
            log.append({"epoch": step // STEPS, "steps": step, "train_loss": tot / STEPS, "holdout_loss": hl,
                        "holdout_auc": auc, "sec": time.time() - t0})
            print(name, {k: round(v, 4) for k, v in log[-1].items()}, flush=True)
            if auc > best[0]:
                best = (auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, step // STEPS)
            tot, t0 = 0.0, time.time()
    model.load_state_dict(best[1])
    torch.save(best[1], CP3 / f"net_{name}.pt")
    evaluate(model, crops, idx, dev, name, degrades, dict(crop=crop, aug=aug_name, train_frac=frac, seed=seed,
                                                          n_train=len(fit), best_epoch=best[2], train_set=train_set))
    pd.DataFrame(log).assign(run=name, crop=crop, aug=aug_name, train_frac=frac, n_train=len(fit), seed=seed,
                             best_epoch=best[2], train_set=train_set).to_parquet(CP3 / f"log_{name}.parquet", index=False)
    print(name, "всего", round(time.time() - t_start), "с", flush=True)


def evaluate(model, crops, idx, dev, name, degrades, meta):
    """Баллы (логиты): чистые holdout, calib, val, test и испорченные val, test."""
    out = []
    for deg in degrades:
        parts = ["holdout", "calib", "val", "test"] if deg == "clean" else ["val", "test"]
        rows = idx.index[idx["part"].isin(parts)].to_numpy()
        out.append(pd.DataFrame({"row": rows, "part": idx.loc[rows, "part"].to_numpy(), "degrade": deg,
                                 "score": predict(model, crops, rows, dev, deg)}))
    pd.concat(out).assign(**meta).to_parquet(CP3 / f"scores_{name}.parquet", index=False)


# Очередь запусков: (нарезка, аугментация, доля данных, seed, на какой порче проверять)
CLEAN = ["clean"]
QUEUES = {
    "align": [("align", "flip", 1, s, DEGRADE) for s in (42, 43)] + [("det", "flip", 1, s, CLEAN) for s in (42, 43)],
    "base":  [("align", "flip", 1, s, DEGRADE) for s in (42, 43, 44, 45, 46)],
    "curve": [("align", "flip", f, s, CLEAN) for s in (42, 43, 44) for f in (0.1, 0.25, 0.5)],
    "aug":   [("align", a, 1, s, DEGRADE) for s in (42, 43, 44) for a in AUGS if a != "flip"],
    "big":   [("align", "flip", 1, s, DEGRADE, "big") for s in (42, 43, 44)],
    "big_all": [("align", "all", 1, s, DEGRADE, "big") for s in (42, 43, 44)],
}

if __name__ == "__main__":
    for q in sys.argv[1:]:
        for job in QUEUES[q]:
            train(*job)
