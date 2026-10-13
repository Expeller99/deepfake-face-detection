# Шаг 14 плана EDA: бейзлайны на кэше кропов (src/of_crops.py).
#
#   fft            FFT-спектр (радиальный профиль) + логистическая регрессия
#   probe          замороженная ResNet-18 (ImageNet): признаки после layer1..layer4 + логрегрессия
#   ft CFG SEED    дообучение layer4 + новый выход ResNet-18 с аугментациями CFG
#
# Каждый этап пишет оценки (score) для лиц val/test в results/baseline/*.parquet,
# тяжёлые признаки и веса моделей в results/cache/.
# Запуск: .venv/bin/python src/of_baseline.py fft probe
#         .venv/bin/python src/of_baseline.py ft det_flip 42
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

cv2.setNumThreads(1)  # параллелим сами (по лицам), потоки cv2 только мешают

sys.path.insert(0, str(Path(__file__).resolve().parent))
from of_data import CACHE, RESULTS, ROOT, SEED  # noqa: E402

os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
OUT_DIR = RESULTS / "baseline"
OUT_DIR.mkdir(exist_ok=True)
FULL, VIEW, INP = 256, 208, 224   # кэш x1,6 -> центр x1,3 -> вход сети
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # нормализация ImageNet
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Конфигурации аугментаций для дообучения (crop = какой кэш кропов)
CONFIGS = {
    "det_none":  dict(crop="det"),
    "det_flip":  dict(crop="det", flip=True),
    "ann_flip":  dict(crop="ann", flip=True),                       # контроль: кроп по разметке
    "det_jpeg_scale": dict(crop="det", flip=True, jpeg=True, scale=True),
    "det_full":  dict(crop="det", flip=True, jpeg=True, scale=True, blur=True),
    "det_color": dict(crop="det", flip=True, jpeg=True, scale=True, blur=True, color=True),
}
DEGRADE = ["clean", "jpeg50", "down50"]  # как портим тестовые кропы для проверки устойчивости


def load_index():
    return pd.read_parquet(CACHE / "crops_index.parquet")


def crops(kind):
    return np.load(CACHE / f"crops_{kind}.npy", mmap_mode="r")


def jpeg(img, q):
    """Пересжатие JPEG с качеством q (cv2 ждёт BGR, поэтому переводим туда и обратно)."""
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]


def resize(img, side):
    interp = cv2.INTER_AREA if img.shape[0] > side else cv2.INTER_CUBIC
    return cv2.resize(img, (side, side), interpolation=interp)


def color_jitter(img, rng):
    """Сильный color jitter: яркость, контраст, насыщенность +-40%, оттенок +-0,1 оборота."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-18, 18)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.4)
    hsv[..., 2] *= rng.uniform(0.6, 1.4)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    c = rng.uniform(0.6, 1.4)
    out = (out - out.mean()) * c + out.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def make_view(img, cfg=None, rng=None, degrade="clean", inp=INP):
    """Из кропа x1,6 (256 px) делает вход сети 224 px.
    Без аугментаций: центр 208 px (= кроп x1,3) -> 224. Порядок аугментаций повторяет жизнь:
    сначала кадрирование, потом сжатие и размытие, потом геометрия и цвет."""
    cfg = cfg or {}
    side, x0, y0 = VIEW, (FULL - VIEW) // 2, (FULL - VIEW) // 2
    if cfg.get("scale"):                       # случайный масштаб кропа x1,2..x1,6 и сдвиг до 8 px
        side = int(round(FULL * rng.uniform(1.2, 1.6) / 1.6))
        c = (FULL - side) // 2
        x0, y0 = np.clip(c + rng.integers(-8, 9, 2), 0, FULL - side)
    v = np.ascontiguousarray(img[y0:y0 + side, x0:x0 + side])
    if degrade == "jpeg50":
        v = jpeg(v, 50)
    elif degrade == "down50":
        v = resize(v, side // 2)
    if cfg.get("jpeg") and rng.random() < 0.5:
        v = jpeg(v, rng.integers(30, 96))
    if cfg.get("blur") and rng.random() < 0.3:
        if rng.random() < 0.5:
            v = cv2.GaussianBlur(v, (0, 0), rng.uniform(0.5, 1.5))
        else:
            v = resize(v, int(side * rng.uniform(0.35, 0.7)))
    v = resize(v, inp)
    if cfg.get("flip") and rng.random() < 0.5:
        v = v[:, ::-1]
    if cfg.get("color") and rng.random() < 0.8:
        v = color_jitter(np.ascontiguousarray(v), rng)
    return np.ascontiguousarray(v)


# ---------------------------------------------------------------- FFT + логрегрессия
def fft_profile(img, n_bins=64):
    """Радиальный профиль спектра: log-мощность 2D FFT серой картинки, усреднённая по кольцам
    одинаковой частоты (от низких к высоким). Это классический простой признак генератора
    (Durall et al. 2020): GAN часто искажают энергию на высоких частотах."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))  # окно убирает «крест» от краёв
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    h, w = p.shape
    yy, xx = np.indices(p.shape)
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    b = np.minimum((r * n_bins).astype(int), n_bins)
    prof = np.bincount(b.ravel(), p.ravel(), n_bins + 1) / np.maximum(np.bincount(b.ravel(), None, n_bins + 1), 1)
    return prof[:n_bins] - prof[:n_bins].mean()   # вычитаем среднее: важна форма, а не общая яркость


def fft_features(kind, idx, degrade):
    mm = crops(kind)
    return np.stack([fft_profile(make_view(mm[i], degrade=degrade, inp=VIEW)) for i in idx])


def fit_lr(X, y, Xh, yh):
    """Логрегрессия со стандартизацией; C выбираем по AUC на holdout (деление по source_id)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y)
        a = roc_auc_score(yh, m.predict_proba(Xh)[:, 1])
        if best is None or a > best[0]:
            best = (a, C, m)
    return best


def run_fft():
    idx = load_index()
    rows = []
    for kind in ["det", "ann"]:
        feats = {}
        for deg in DEGRADE:
            path = CACHE / f"fft_{kind}_{deg}.npy"
            if not path.exists():
                todo = np.arange(len(idx)) if deg == "clean" else np.flatnonzero(idx["part"].isin(["val", "test"]))
                f = np.full((len(idx), 64), np.nan, np.float32)
                f[todo] = fft_features(kind, todo, deg)
                np.save(path, f)
            feats[deg] = np.load(path)
        fit, hold = (idx["part"] == "fit").to_numpy(), (idx["part"] == "holdout").to_numpy()
        a, C, m = fit_lr(feats["clean"][fit], idx["y_fake"][fit], feats["clean"][hold], idx["y_fake"][hold])
        print(f"fft {kind}: holdout AUC {a:.3f}, C={C}")
        ev = idx["part"].isin(["val", "test"]).to_numpy()
        for deg in DEGRADE:
            rows.append(pd.DataFrame({"row": np.flatnonzero(ev), "model": f"fft_lr_{kind}", "seed": SEED, "degrade": deg,
                                      "score": m.predict_proba(feats[deg][ev])[:, 1]}))
    pd.concat(rows).to_parquet(OUT_DIR / "scores_fft.parquet", index=False)


# ---------------------------------------------------------------- ResNet-18
def device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def to_tensor(batch):
    import torch
    x = (np.stack(batch).astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def resnet(pretrained=True):
    import torchvision
    return torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)


def stage_features(model, x):
    """Средние по пространству активации после каждого блока: 64 + 128 + 256 + 512 признаков."""
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    out = []
    for layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
        x = layer(x)
        out.append(x.mean(dim=(2, 3)))
    return out


def run_probe():
    import torch
    idx = load_index()
    dev = device()
    model = resnet().to(dev).eval()
    rows, summary = [], []
    for kind in ["det", "ann"]:
        path = CACHE / f"probe_{kind}.npy"
        if not path.exists():
            mm = crops(kind)
            feats = []
            with torch.no_grad():
                for s in range(0, len(idx), 256):
                    x = to_tensor([make_view(mm[i]) for i in range(s, min(s + 256, len(idx)))]).to(dev)
                    feats.append(torch.cat(stage_features(model, x), 1).cpu().numpy().astype(np.float16))
            np.save(path, np.concatenate(feats))
        F = np.load(path).astype(np.float32)
        fit, hold = (idx["part"] == "fit").to_numpy(), (idx["part"] == "holdout").to_numpy()
        ev = idx["part"].isin(["val", "test"]).to_numpy()
        cols = {"layer1": slice(0, 64), "layer2": slice(64, 192), "layer3": slice(192, 448), "layer4": slice(448, 960)}
        for name, sl in cols.items():
            a, C, m = fit_lr(F[fit][:, sl], idx["y_fake"][fit], F[hold][:, sl], idx["y_fake"][hold])
            print(f"probe {kind} {name}: holdout AUC {a:.3f}, C={C}")
            rows.append(pd.DataFrame({"row": np.flatnonzero(ev), "model": f"probe_{name}_{kind}", "seed": SEED,
                                      "degrade": "clean", "score": m.predict_proba(F[ev][:, sl])[:, 1]}))
    pd.concat(rows).to_parquet(OUT_DIR / "scores_probe.parquet", index=False)


class CropDS:
    """Набор кропов для обучения и оценки: кропы читаются из memmap, аугментации на CPU.
    Итерация отдаёт батчи (x, y). Батчи собирает пул потоков: cv2 и numpy отпускают GIL,
    а процессы DataLoader на macOS (spawn) у нас зависали."""

    def __init__(self, kind, rows, y, cfg=None, degrade="clean", shuffle=False, bs=128, seed=SEED):
        self.kind, self.rows, self.y, self.cfg, self.degrade = kind, np.asarray(rows), np.asarray(y), cfg, degrade
        self.shuffle, self.bs, self.seed, self.epoch = shuffle, bs, seed, 0
        self.mm = crops(kind)

    def __len__(self):
        return (len(self.rows) + self.bs - 1) // self.bs

    def item(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))   # своя случайность у каждого лица и эпохи
        v = make_view(self.mm[self.rows[i]], self.cfg, rng, self.degrade)
        return (v.astype(np.float32) / 255 - MEAN) / STD

    def __iter__(self):
        import torch
        from concurrent.futures import ThreadPoolExecutor
        order = np.random.default_rng((self.seed, self.epoch)).permutation(len(self.rows)) if self.shuffle else np.arange(len(self.rows))
        chunks = [order[s:s + self.bs] for s in range(0, len(order), self.bs)]
        with ThreadPoolExecutor(12) as ex:
            pending = [ex.map(self.item, c) for c in chunks[:2]]          # 2 батча готовятся заранее
            for k, c in enumerate(chunks):
                x = np.stack(list(pending.pop(0)))
                if k + 2 < len(chunks):
                    pending.append(ex.map(self.item, chunks[k + 2]))
                yield torch.from_numpy(x.transpose(0, 3, 1, 2).copy()), torch.from_numpy(self.y[c].astype(np.float32))
        self.epoch += 1


def loader(ds, shuffle, bs=128):
    ds.shuffle, ds.bs = shuffle, bs
    return ds


def predict(model, dl, dev, with_emb=False):
    import torch
    model.eval()
    scores, embs = [], []
    feat = {}
    h = model.avgpool.register_forward_hook(lambda m, i, o: feat.__setitem__("e", o.flatten(1)))
    with torch.no_grad():
        for x, _ in dl:
            scores.append(torch.sigmoid(model(x.to(dev))).squeeze(1).cpu().numpy())
            if with_emb:
                embs.append(feat["e"].cpu().numpy().astype(np.float16))
    h.remove()
    return np.concatenate(scores), (np.concatenate(embs) if with_emb else None)


def run_ft(cfg_name, seed, epochs=6):
    import torch
    from sklearn.metrics import roc_auc_score
    cfg = CONFIGS[cfg_name]
    torch.manual_seed(seed)
    np.random.seed(seed)
    idx = load_index()
    dev = device()
    model = resnet()
    model.fc = torch.nn.Linear(512, 1)
    for name, p in model.named_parameters():      # учим только layer4 и новый выход
        p.requires_grad = name.startswith(("layer4", "fc"))
    model = model.to(dev)
    opt = torch.optim.AdamW([{"params": model.layer4.parameters(), "lr": 3e-4},
                             {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    fit, hold = idx[idx["part"] == "fit"], idx[idx["part"] == "holdout"]
    dl_fit = loader(CropDS(cfg["crop"], fit.index, fit["y_fake"], cfg, seed=seed), shuffle=True)
    dl_hold = loader(CropDS(cfg["crop"], hold.index, hold["y_fake"]), shuffle=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl_fit))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, log = (-1, None), []
    for ep in range(epochs):
        model.train()
        for m in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
            m.eval()                                # замороженные слои: статистики BatchNorm не трогаем
        t0, tot, n_batches = time.time(), 0.0, 0
        for x, y in dl_fit:
            x, y = x.to(dev), y.to(dev)
            loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            if n_batches == 0:
                print('первый батч за', round(time.time() - t0, 1), 'с', flush=True)
            n_batches += 1
        s, _ = predict(model, dl_hold, dev)
        auc = roc_auc_score(hold["y_fake"], s)
        log.append({"epoch": ep + 1, "train_loss": tot / len(fit), "holdout_auc": auc, "sec": time.time() - t0})
        print(cfg_name, seed, log[-1], flush=True)
        if auc > best[0]:
            best = (auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    torch.save(best[1], CACHE / f"ft_{cfg_name}_{seed}.pt")
    # Оценка: val и test, чистые и испорченные кропы; для «своего» кропа и для другого типа кропа
    ev = idx[idx["part"].isin(["val", "test"])]
    rows = []
    for kind in ["det", "ann"]:
        for deg in (DEGRADE if kind == cfg["crop"] else ["clean"]):
            s, emb = predict(model, loader(CropDS(kind, ev.index, ev["y_fake"], degrade=deg), shuffle=False), dev,
                             with_emb=(kind == cfg["crop"] and deg == "clean"))
            rows.append(pd.DataFrame({"row": ev.index, "model": f"ft_{cfg_name}", "eval_crop": kind, "seed": seed,
                                      "degrade": deg, "score": s}))
            if emb is not None:
                np.save(CACHE / f"emb_ft_{cfg_name}_{seed}.npy", emb)
    pd.concat(rows).to_parquet(OUT_DIR / f"scores_ft_{cfg_name}_{seed}.parquet", index=False)
    pd.DataFrame(log).assign(model=f"ft_{cfg_name}", seed=seed).to_parquet(OUT_DIR / f"log_ft_{cfg_name}_{seed}.parquet", index=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "ft":
        run_ft(args[1], int(args[2]))
    else:
        for a in args:
            {"fft": run_fft, "probe": run_probe}[a]()
