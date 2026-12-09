# Ячейки ноутбука EDA: приложение с техническими проверками.
CELLS = []


def md(t):
    CELLS.append(("md", t))


def code(t):
    CELLS.append(("code", t))


md(r"""
---
# Приложение. Технические проверки

Проверки, результат которых короткий («всё в порядке» или одно число), но которые обязательно нужно
сделать перед анализом. Их выводы использованы в разделе 1.4.
""")

md(r"""
## A1. Файлы кадров: читаемость, размеры, EXIF, JPEG

- **Читаемость**: каждый файл полностью декодируется (`im.load()` читает все пиксели).
- **EXIF Orientation**: поле метаданных «поверни картинку при показе». Разные библиотеки учитывают его
  по-разному, и если разметчик видел фото повёрнутым, рамки окажутся не на лицах.
- **Качество JPEG** оцениваем по таблицам квантования: перебираем качество 1…100 и ищем, с какой
  стандартной таблицей libjpeg совпадает таблица файла. Для нестандартных таблиц оценка неточна,
  поэтому храним флаг «совпала точно».
""")

code(r"""
by = frames.groupby("split")
a1 = pd.DataFrame({
    "файлов": by.size(), "читается": by["exists"].mean(),
    "размер = JSON": by.apply(lambda g: ((g["w_file"] == g["width"]) & (g["h_file"] == g["height"])).mean()),
    "RGB": by["mode"].apply(lambda s: (s == "RGB").mean()),
    "MD5-копий": by["md5"].apply(lambda s: s.duplicated().sum()),
    "без EXIF": by["n_exif_tags"].apply(lambda s: (s == 0).mean()),
    "Orientation != 1": by["exif_orient"].apply(lambda s: (s != 1).sum()),
    "JPEG q (мин..макс)": by["jpeg_q"].apply(lambda s: f"{s.min():.0f}..{s.max():.0f}"),
    "таблица стандартная": by["jpeg_std_table"].mean(),
    "длинная сторона = 1024": by.apply(lambda g: (g[["width", "height"]].max(axis=1) == 1024).mean()),
    "макс. сторона, px": by.apply(lambda g: g[["width", "height"]].max(axis=1).max()),
}).loc[SPLITS]
a1.style.format({c: "{:.1%}" for c in ["читается", "размер = JSON", "RGB", "без EXIF", "таблица стандартная", "длинная сторона = 1024"]})
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
long_side = frames[["width", "height"]].max(axis=1)
for s in SPLITS:
    axes[0].hist(long_side[frames["split"] == s], bins=np.logspace(np.log10(300), np.log10(8000), 60), histtype="step", lw=2, density=True, color=SPLIT_COLOR[s], label=s)
axes[0].set_xscale("log"); axes[0].set_xticks([300, 500, 1024, 2000, 4000, 8000], ["300", "500", "1024", "2000", "4000", "8000"])
axes[0].xaxis.set_minor_formatter(mpl.ticker.NullFormatter())    # без подписей мелких делений, иначе они налезают
axes[0].set_xlabel("длинная сторона кадра, px (лог)"); axes[0].legend(); axes[0].set_title("Почти все кадры 1024 px")
short = frames[["width", "height"]].min(axis=1)
axes[1].hist(short[long_side == 1024], bins=60, color="#2a78d6"); axes[1].set_xlabel("короткая сторона у кадров 1024 px")
axes[1].set_title("Короткая сторона: 683 и 768 (пропорции 3:2 и 4:3)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Итог A1.** Все 70 300 файлов читаются, размеры совпадают с JSON, все RGB. EXIF нет ни у одного файла,
поворотов нет. Все кадры сохранены JPEG качества 100 со стандартными таблицами. 99,0–99,3% кадров
уменьшены до 1024 px по длинной стороне. Значит, ни формат файла, ни размер кадра, ни метаданные не
могут отличать real от fake. Обратная сторона: сжатых фото, как после мессенджера, в данных нет, поэтому
устойчивость к сжатию проверяем отдельно (раздел 16). Побайтовых копий (MD5) нет, но это не исключает дублей по содержимому
(шаг 2).
""")

md(r"""
## A2. Геометрия разметки
""")

code(r"""
g = faces
poly_area = np.array([polygon_area(s) for s in g["segmentation"]])
def poly_out(seg, x, y, w, h):
    p = np.concatenate([np.array(s, float).reshape(-1, 2) for s in seg])
    return max(0.0, np.maximum(x - p[:, 0], p[:, 0] - (x + w)).max(), np.maximum(y - p[:, 1], p[:, 1] - (y + h)).max())
out_px = np.array([poly_out(*r) for r in g[["segmentation", "x", "y", "w", "h"]].itertuples(index=False)])
a2 = pd.Series({
    "рамка выходит за кадр": int(((g["x"] < 0) | (g["y"] < 0) | (g["x"] + g["w"] > g["width"]) | (g["y"] + g["h"] > g["height"])).sum()),
    "ширина или высота рамки <= 0": int(((g["w"] <= 0) | (g["h"] <= 0)).sum()),
    "полигон выходит за рамку > 2 px": int((out_px > 2).sum()),
    "вырожденный полигон (площадь 0)": int((poly_area == 0).sum()),
    "маска из нескольких полигонов (лицо частично закрыто)": int((g["segmentation"].apply(len) > 1).sum()),
}, name="лиц").to_frame()
display(a2)

# area в JSON: геометрическая площадь полигона или число пикселей маски? Проверяем на 3 000 лицах
def mask_pixels_local(seg, x, y, w, h, pad=4):
    shifted = [(np.array(p, float).reshape(-1, 2) - [int(x) - pad, int(y) - pad]).ravel().tolist() for p in seg]
    return int(polygon_mask(shifted, int(h) + 2 * pad + 2, int(w) + 2 * pad + 2).sum())
smp = g.sample(3000, random_state=SEED)
ratio = pd.DataFrame({"side": smp["face_side_px"],
                      "area / пиксели маски": smp["area"] / [max(mask_pixels_local(*r), 1) for r in smp[["segmentation", "x", "y", "w", "h"]].itertuples(index=False)],
                      "area / площадь полигона": smp["area"] / np.maximum(poly_area[smp.index], 1)})
ratio.groupby(pd.cut(ratio["side"], [0, 32, 64, 128, 1e9]), observed=True)[["area / пиксели маски", "area / площадь полигона"]].median()
""")

md(r"""
**Итог A2.** Рамок за кадром, нулевых рамок и полигонов, вылезающих за рамку, нет. Поле `area` равно
**числу пикселей маски** (отношение 0,99–1,01), а не геометрической площади полигона (у лиц < 32 px
разница до 20% из-за граничных пикселей), поэтому долю маски считаем по `area`. 14 полигонов
вырожденные. Многополигонные маски означают частично закрытые лица, это нормально.
""")

md(r"""
## A3. Сверка со статьёй и кадры без разметки
""")

code(r"""
paper = pd.DataFrame({"кадров": [44122, 7308, 18895], "лиц": [151364, 15352, 49750], "real": [85392, 4786, 21071],
                      "fake": [65972, 10566, 28670]}, index=["Train", "Val", "Test-Dev"]).loc[SPLITS]
ours = pd.DataFrame({"кадров": frames.groupby("split").size(), "лиц": faces.groupby("split").size(),
                     "real": faces[faces["label"] == "real"].groupby("split").size(),
                     "fake": faces[faces["label"] == "fake"].groupby("split").size()}).loc[SPLITS]
display(pd.concat({"статья": paper, "JSON": ours, "JSON - статья": ours - paper}, axis=1))
orph = {s: sorted({p.name for p in (IMAGES / s).glob("*.jpg")} - {Path(f).name for f in frames.loc[frames["split"] == s, "file_name"]}) for s in SPLITS}
print("Файлов на диске без записи в JSON:", {s: len(v) for s, v in orph.items()})
extra = [(s, f) for s in SPLITS for f in orph[s]]
if extra:
    fig, axes = plt.subplots(1, 6, figsize=(18, 3))
    for ax, (s, f) in zip(axes, [extra[k] for k in np.linspace(0, len(extra) - 1, 6).astype(int)]):
        ax.imshow(read_rgb(IMAGES / s / f)); ax.axis("off"); ax.set_title(f"{s}/{f}", fontsize=8)
    fig.suptitle("Кадры архива без разметки: толпы, люди вдали, статуи")
    plt.tight_layout(); plt.show()
""")

md(r"""
**Итог A3.** В JSON на 25 кадров и 498 лиц Train меньше, чем в таблице статьи (в основном real), в
Val и Test-Dev разница 7 и 32 лица; в самой статье для Test-Dev real + fake не сходится с итогом.
Номера кадров и лиц в JSON идут подряд, то есть записи не вырезали из готового файла. В архиве Train
лежат 288 кадров без разметки: сцены без «пригодных» лиц. Используем JSON, эти кадры исключаем.
""")

md(r"""
## A4. Ключи разметки
""")

code(r"""
keys = set(zip(frames["split"], frames["image_id"]))
pd.Series({
    "ключ кадра (split, image_id) уникален": not frames.duplicated(["split", "image_id"]).any(),
    "ключ лица (split, face_id) уникален": not faces.duplicated(["split", "face_id"]).any(),
    "каждое лицо ссылается на существующий кадр": set(zip(faces["split"], faces["image_id"])) <= keys,
    "у каждого кадра есть лицо": set(zip(faces["split"], faces["image_id"])) == keys,
    "метки только 0 и 1": faces["category_id"].isin([0, 1]).all(),
    "имена файлов уникальны": not frames["file_name"].duplicated().any(),
}, name="выполнено").to_frame()
""")

md(r"""
## A5. Как dHash видит кадр
""")

code(r"""
g0 = cv2.cvtColor(frame_img("Val", 0), cv2.COLOR_RGB2GRAY)
small = cv2.resize(g0, (9, 8), interpolation=cv2.INTER_AREA)
bits = (small[:, 1:].astype(int) > small[:, :-1].astype(int)).astype(int)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1.6, 1, 1]})
axes[0].imshow(g0, cmap="gray"); axes[0].set_title("кадр")
axes[1].imshow(small, cmap="gray", vmin=0, vmax=255); axes[1].set_title("уменьшен до 9x8")
axes[2].imshow(bits, cmap="Greys", vmin=0, vmax=1); axes[2].set_title("64 бита: «сосед справа ярче?»")
for (r, c), v in np.ndenumerate(bits):
    axes[2].text(c, r, v, ha="center", va="center", color="red", fontsize=9)
for ax in axes:
    ax.axis("off")
plt.tight_layout(); plt.show()
print(f"dHash = {dhash(g0):016x}")
""")
