# Картинки для презентации EDA (рисуются заново крупно; остальные взяты из выполненного EDA.ipynb).
# Запуск: .venv/bin/python presentation/make_figs.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from of_data import read_rgb, crop_face, load_split, draw_faces, CACHE, RESULTS  # noqa: E402
from of_metrics import basic  # noqa: E402

OUT = ROOT / "presentation" / "img"
INK, MUTED = "#1f2430", "#6b7280"
REAL, FAKE = "#1baf7a", "#eb6834"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13, "axes.edgecolor": "#c9ccd3",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})

df = pd.read_parquet(RESULTS / "attributes.parquet")
# путь к кадру собираем от текущего расположения проекта (в кэше старые абсолютные пути)
from of_data import IMAGES  # noqa: E402
_fr = pd.read_parquet(CACHE / "frames_step3.parquet")
path_of = pd.Series([str(IMAGES / s_ / Path(fn).name) for s_, fn in zip(_fr["split"], _fr["file_name"])],
                    index=pd.MultiIndex.from_frame(_fr[["split", "image_id"]]))


def save_rgb(img, name, quality=92):
    cv2.imwrite(str(OUT / name), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])


# 1. Обложка: одно фото с рамками real / fake
_, faces_td = load_split("Test-Dev")
hero = draw_faces(read_rgb(path_of[("Test-Dev", 16239)]), faces_td[faces_td["image_id"] == 16239])
save_rgb(hero, "hero_frame.jpg")

# 2. Одно лицо до и после подмены и карта разницы (одна рамка на обе копии)
cols = []
for src in [165786, 199764, 194427]:
    g = df[df["face_src_id"] == src]
    r, f = g[g["label"] == "real"].iloc[0], g[g["label"] == "fake"].iloc[0]
    box = (r["x"], r["y"], r["w"], r["h"])
    a = crop_face(read_rgb(path_of[(r["split"], r["image_id"])]), *box, scale=1.5, out=360)
    b = crop_face(read_rgb(path_of[(f["split"], f["image_id"])]), *box, scale=1.5, out=360)
    diff = np.clip(np.abs(a.astype(int) - b.astype(int)).sum(axis=2) * 2.2, 0, 255).astype(np.uint8)
    diff = cv2.applyColorMap(diff, cv2.COLORMAP_MAGMA)[:, :, ::-1]
    cols.append((a, b, diff))
fig, axes = plt.subplots(3, 3, figsize=(9, 8.75), dpi=170)
for j, (a, b, d) in enumerate(cols):
    for i, (im, t, c) in enumerate([(a, "оригинал (real)", REAL), (b, "подделка (fake)", FAKE), (d, "что изменил генератор", INK)]):
        ax = axes[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if j == 0:
            ax.set_ylabel(t, color=c, fontsize=15, fontweight="bold", labelpad=8)
plt.subplots_adjust(wspace=0.04, hspace=0.04, left=0.07, right=1, top=1, bottom=0)
fig.savefig(OUT / "before_after.jpg", facecolor="white"); plt.close(fig)

# 3. Аугментации: сколько подделок из 100 ловим при 1% ложных тревог (среднее Val и Test-Dev, 2 запуска)
idx = pd.read_parquet(CACHE / "crops_index.parquet")
rows = []
for cfg, name in [("det_flip", "без аугментаций"), ("det_full", "с аугментациями")]:
    for seed in [42, 43]:
        s = pd.read_parquet(RESULTS / "baseline" / f"scores_ft_{cfg}_{seed}.parquet")
        s = s[s["eval_crop"] == "det"].join(idx[["part", "y_fake"]], on="row")
        for (deg, part), g in s.groupby(["degrade", "part"]):
            rows.append({"cfg": name, "deg": deg, "tpr": basic(g["y_fake"], g["score"])["tpr@1%"] * 100})
aug = pd.DataFrame(rows).groupby(["cfg", "deg"])["tpr"].mean().unstack()
print(aug.round(1))
tests = [("clean", "обычные фото"), ("jpeg50", "сжатые\n(как в мессенджере)"), ("down50", "уменьшенные\n(мелкое лицо)")]
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=170)
x = np.arange(len(tests)); w = 0.36
for k, (name, color) in enumerate([("без аугментаций", "#9aa3b2"), ("с аугментациями", "#2a78d6")]):
    vals = [aug.loc[name, t] for t, _ in tests]
    bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=color, label=name, zorder=3)
    for bx, v in zip(bars, vals):
        ax.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)
ax.set_xticks(x, [t for _, t in tests], fontsize=13); ax.set_ylim(0, 108)
ax.set_ylabel("поймано подделок из 100\n(при 1% ложных тревог)", fontsize=12)
ax.grid(axis="y", color="#e6e8ec", zorder=0); ax.set_axisbelow(True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="upper right", fontsize=12, ncols=2, bbox_to_anchor=(1, 1.12))
plt.tight_layout(); fig.savefig(OUT / "aug_chart.jpg", facecolor="white"); plt.close(fig)
print("готово")

# 4. Где модель слабее: доля пойманных подделок при 1% ложных тревог по группам лиц (доученная сеть, seed 42)
from matplotlib.patches import Patch  # noqa: E402
from of_metrics import report  # noqa: E402
s = pd.read_parquet(RESULTS / "baseline" / "scores_ft_det_flip_42.parquet")
s = s[(s["eval_crop"] == "det") & (s["degrade"] == "clean")]
ev = idx.loc[s["row"].to_numpy()].assign(score=s["score"].to_numpy())
ev["светлота"] = pd.cut(ev["face_L_mean"], [0, 35, 55, 70, 101], labels=["L1", "L2", "L3", "L4"])
panels = [("size_bin", "Размер лица, px", ["32-64", "64-128", "128-256", ">=256"], ["32–64", "64–128", "128–256", "≥ 256"]),
          ("светлота", "Светлота лица", ["L1", "L2", "L3", "L4"], ["тёмные\n< 35", "35–55", "55–70", "светлые\n> 70"]),
          ("pose_bin", "Поворот головы", ["анфас <15°", "полупрофиль 15-45°", "профиль >45°"], ["анфас", "полупрофиль", "профиль"])]
SETS = [("val", "Val", "#9aa3b2"), ("test", "Test-Dev", "#2a78d6")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), dpi=170, gridspec_kw={"width_ratios": [4, 4, 3]})
for ax, (col, title, groups, labels) in zip(axes, panels):
    w = 0.38
    tabs = {part: report(ev[ev["part"] == part], by=col, ci=False).assign(группа=lambda d: d["группа"].astype(str)).set_index("группа")
            for part, _, _ in SETS}
    for i, g in enumerate(groups):
        vals = [tabs[part]["tpr@1%"].get(g, np.nan) for part, _, _ in SETS]
        if all(pd.isna(v) for v in vals):
            ax.text(i, 4, "мало\nданных", ha="center", va="bottom", fontsize=10, color=MUTED)
        for k, ((part, name, color), v) in enumerate(zip(SETS, vals)):
            xi = i + (k - 0.5) * (w + 0.02)
            if pd.isna(v):
                continue
            ax.bar(xi, v * 100, w, color=color, zorder=3)
            ax.text(xi, v * 100 + 1.5, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticks(np.arange(len(groups)), labels, fontsize=11); ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="y", color="#e6e8ec", zorder=0); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("поймано подделок из 100", fontsize=12)
fig.legend(handles=[Patch(color=c, label=n) for _, n, c in SETS], frameon=False, fontsize=12, ncols=2, loc="upper right")
plt.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "bins_chart.jpg", facecolor="white"); plt.close(fig)
print("bins готово")

# 5. Состав частей датасета: сколько лиц и какая доля настоящих
from sklearn.metrics import roc_auc_score  # noqa: E402
parts = ["Train", "Val", "Test-Dev"]
cnt = df.groupby(["split", "label"]).size().unstack().loc[parts]
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=190)
for i, p in enumerate(parts):
    r, f = cnt.loc[p, "real"], cnt.loc[p, "fake"]
    tot = r + f
    ax.barh(i, r / tot * 100, color=REAL, height=0.72)
    ax.barh(i, f / tot * 100, left=r / tot * 100, color=FAKE, height=0.72)
    ax.text(2, i, f"real\n{r / tot:.0%}", va="center", ha="left", color="white", fontsize=15, fontweight="bold", linespacing=1.1)
    ax.text(98, i, f"fake\n{f / tot:.0%}", va="center", ha="right", color="white", fontsize=15, fontweight="bold", linespacing=1.1)
    ax.text(-2, i, f"{p}\n{tot:,} лиц".replace(",", " "), va="center", ha="right", fontsize=14)
ax.set_xlim(0, 100); ax.set_ylim(-0.6, 2.6); ax.invert_yaxis(); ax.axis("off")
plt.subplots_adjust(left=0.27, right=0.99, top=0.98, bottom=0.02)
fig.savefig(OUT / "split_chart.jpg", facecolor="white"); plt.close(fig)

# 6. Какие признаки сами по себе подсказывают метку: симметричный AUC по частям датасета (крупно)
RU = {"n_faces_in_frame": "число лиц на фото", "noise_est": "зернистость (шум)", "hf_ratio": "мелкая рябь (высокие частоты)",
      "sharp_lap": "чёткость", "abs_yaw": "поворот головы влево-вправо", "face_side_px": "размер лица", "bbox_frac": "доля кадра под лицом",
      "face_L_std": "разброс светлоты лица", "face_L_mean": "светлота лица", "cy": "положение по вертикали", "pitch": "наклон вверх-вниз",
      "bg_L_mean": "светлота фона", "lr_asym": "боковой свет", "roll": "наклон к плечу", "ita": "светлота кожи (ITA)",
      "cx": "положение по горизонтали", "mask_frac_of_bbox": "доля маски в рамке"}
auc = pd.DataFrame({p: {c: (lambda a: max(a, 1 - a))(roc_auc_score(g.dropna(subset=[c])["y_fake"], g.dropna(subset=[c])[c]))
                        for c in RU} for p, g in df.groupby("split")})[parts].sort_values("Train", ascending=False)
fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=170)
im = ax.imshow(auc.values, cmap="Oranges", vmin=0.5, vmax=0.8, aspect="auto")
ax.set_xticks(range(3), parts, fontsize=14); ax.xaxis.tick_top()
ax.set_yticks(range(len(auc)), [RU[c] for c in auc.index], fontsize=13)
for (i, j), v in np.ndenumerate(auc.values):
    ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=13, color="white" if v > 0.66 else INK, fontweight="bold")
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
plt.tight_layout(); fig.savefig(OUT / "radar_big.jpg", facecolor="white"); plt.close(fig)
print(auc.round(2).head(4))

# 7. Связи признаков (корреляция Спирмена, Train), крупно
FEAT = {"face_side_px": "размер лица", "n_faces_in_frame": "лиц на фото", "cy": "положение по вертикали", "abs_yaw": "поворот",
        "face_L_mean": "светлота лица", "lr_asym": "боковой свет", "ita": "светлота кожи ITA",
        "sharp_lap": "чёткость", "noise_est": "зернистость", "hf_ratio": "мелкая рябь"}
corr = df[df["split"] == "Train"][list(FEAT)].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=170)
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
names = list(FEAT.values())
ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=12); ax.set_yticks(range(len(names)), names, fontsize=12)
for (i, j), v in np.ndenumerate(corr.values):
    ax.text(j, i, f"{v:.2f}".replace(".", ",").replace("-", "−"), ha="center", va="center", fontsize=10.5,
            color="white" if abs(v) > 0.6 else INK, fontweight="bold" if abs(v) > 0.45 and i != j else "normal")
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
plt.tight_layout(); fig.savefig(OUT / "corr_big.jpg", facecolor="white"); plt.close(fig)
print("corr готово")


def grouped_bars(ax, cats, series, fmt="{:.0f}", ylabel=""):
    # сгруппированные столбики real / fake с подписями значений
    x = np.arange(len(cats)); w = 0.38
    for k, (name, vals, color) in enumerate(series):
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=color, label=name, zorder=3)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v * 1.02, fmt.format(v).replace(".", ","), ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.set_xticks(x, cats, fontsize=13); ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(axis="y", color="#e6e8ec", zorder=0); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=12, loc="upper left")


# 8. Медианный размер лица по частям датасета
med = df.groupby(["split", "label"])["face_side_px"].median().unstack().loc[parts]
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
grouped_bars(ax, parts, [("настоящие (real)", med["real"].values, REAL), ("подменённые (fake)", med["fake"].values, FAKE)],
             ylabel="медианный размер лица, px")
ax.set_ylim(0, 225)
plt.tight_layout(); fig.savefig(OUT / "size_medians.jpg", facecolor="white"); plt.close(fig)

# 9. Зернистость при одинаковом размере лица (Train)
tr = df[(df["split"] == "Train") & (df["face_side_px"] >= 32)].copy()
tr["sb"] = pd.cut(tr["face_side_px"], [32, 64, 128, 256, 1e9], labels=["32–64", "64–128", "128–256", "≥ 256"], right=False)
nz = tr.groupby(["sb", "label"], observed=True)["noise_est"].median().unstack()
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
grouped_bars(ax, list(nz.index.astype(str)), [("настоящие (real)", nz["real"].values, REAL), ("подменённые (fake)", nz["fake"].values, FAKE)],
             fmt="{:.2f}", ylabel="медианная зернистость (шум)")
ax.set_xlabel("размер лица, px", fontsize=12); ax.set_ylim(0, 2.3)
plt.tight_layout(); fig.savefig(OUT / "noise_by_size.jpg", facecolor="white"); plt.close(fig)
print("size/noise готово")
