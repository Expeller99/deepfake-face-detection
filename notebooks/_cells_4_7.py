# Ячейки ноутбука EDA_part1: шаги 4-7 и общий итог.
CELLS = []


def md(t):
    CELLS.append(("md", t))


def code(t):
    CELLS.append(("code", t))


# =====================================================================
# ШАГ 4. ВИЗУАЛЬНЫЙ ОСМОТР
# =====================================================================
md(r"""
---
# 4. Визуальный осмотр: как выглядят подделки

**Зачем.** Числа не показывают, *как выглядит* подделка, а без этого непонятно, что измеряют метрики
дальше. Смотрим по чек-листу видимых артефактов (из работы Celeb-DF): размытая или «пластиковая»
кожа, видимый шов по краю маски, несовпадение цвета лица и шеи, остатки исходного лица (двойной контур
бровей, очков, подбородка). Всё, что видно глазами, это **гипотезы**, которые проверяют шаги 5–7.
""")

md(r"""
## 4.1 Кропы real и fake рядом и мини-тест «угадай глазами»

24 случайных кропа real и 24 fake из Train (только лица ≥ 64 px, чтобы было что разглядывать). Ниже
перемешанная сетка без подписей: можно угадать самому, ответы в следующей ячейке. В статье
OpenForensics люди угадывали 59,7%, то есть немного лучше монетки.
""")

code(r"""
big = faces[(faces["split"] == "Train") & (faces["face_side_px"] >= 64) & ~faces["ann_conflict"]]
fig, axes = plt.subplots(6, 8, figsize=(16, 12.5))
for col0, lab in [(0, "real"), (4, "fake")]:
    for k, (_, r) in enumerate(big[big["label"] == lab].sample(24, random_state=SEED).iterrows()):
        ax = axes[k // 4, col0 + k % 4]
        ax.imshow(crop_of(r)); ax.axis("off")
        ax.set_title(f"{lab.upper()} {r['face_side_px']:.0f}px", fontsize=8, color=PLOT_COLOR[lab], fontweight="bold")
fig.suptitle("Слева 24 real, справа 24 fake (кроп x1,3, лица >= 64 px)", fontsize=12)
plt.tight_layout(); plt.show()
""")

code(r"""
quiz = pd.concat([big[big["label"] == lab].sample(12, random_state=SEED + 1) for lab in ["real", "fake"]]).sample(frac=1, random_state=SEED)
fig, axes = plt.subplots(3, 8, figsize=(16, 6.4))
for k, (ax, (_, r)) in enumerate(zip(axes.ravel(), quiz.iterrows())):
    ax.imshow(crop_of(r, out=192)); ax.axis("off"); ax.set_title(f"№{k + 1}", fontsize=10)
fig.suptitle("Угадайте: какие лица real, какие fake? (ответ в следующей ячейке)", fontsize=12)
plt.tight_layout(); plt.show()
""")

code(r"""
print("Ответы:", ", ".join(f"№{k + 1}: {lab}" for k, lab in enumerate(quiz["label"])))
""")

md(r"""
**Что видно.** Часть fake выдаёт себя: слишком гладкая, «восковая» кожа, лицо заметно мягче, чем волосы и фон вокруг,
иногда другой оттенок кожи, чем у шеи. Но многие fake выглядят совершенно естественно, а размытые real
легко принять за подделку. Глазами задача трудная: это согласуется с 59,7% у людей в статье.
""")

md(r"""
## 4.2 Оригинал и подделка одного и того же лица

Из шага 2.3: одно и то же лицо в одной копии фото настоящее, в другой подменено. Режем оба кропа по
**одной рамке** и строим карту разницы |real − fake|: она показывает, какие пиксели на самом деле
изменил генератор. Справа маска fake из разметки.
""")

code(r"""
pick = faces[faces["face_src_id"].isin(mixed_src) & (faces["face_side_px"] >= 96)]["face_src_id"].drop_duplicates().sample(5, random_state=SEED + 3)
fig, axes = plt.subplots(len(pick), 4, figsize=(12, 3.1 * len(pick)))
for row_axes, src in zip(axes, pick):
    g = faces[faces["face_src_id"] == src]
    r_real, r_fake = g[g["label"] == "real"].iloc[0], g[g["label"] == "fake"].iloc[0]
    box = (r_real["x"], r_real["y"], r_real["w"], r_real["h"])
    a, b = crop_of(r_real, 1.6, 224, box), crop_of(r_fake, 1.6, 224, box)
    diff = np.abs(a.astype(int) - b.astype(int)).sum(axis=2)
    seg = crop_face(draw_faces(frame_img(r_fake["split"], r_fake["image_id"]), g.loc[[r_fake.name]], letters=False), *box, scale=1.6, out=224)
    for ax, im, t in zip(row_axes, [a, b, diff, seg], ["REAL (оригинал)", "FAKE (подмена)", "|real - fake|", "маска fake"]):
        ax.imshow(im, cmap="magma" if im.ndim == 2 else None, vmin=0, vmax=120 if im.ndim == 2 else None)
        ax.set_title(t, fontsize=9); ax.axis("off")
fig.suptitle("Одно лицо до и после подмены (кроп x1,6 по одной рамке) и карта разницы", y=1.0)
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** Карта разницы светится **только внутри маски**: всё остальное в кадре совпадает. Генератор сохраняет
позу, причёску, освещение и фон, но меняет черты лица, причём сильно: может сменить возраст и даже пол
(мужчина становится ребёнком, женщина девочкой), снять очки. Цвет кожи подгоняется под исходный. Видны
и грубые артефакты: если лицо закрыто рукой, рука внутри маски размывается.
""")

md(r"""
## 4.3 Шов вклейки крупно и высокие частоты

Слева контур маски на кропе, затем участок левой границы маски в 4 раза крупнее, затем
**высокочастотный остаток** = кроп минус его размытая копия: остаются только мелкие детали и шум.
Если вклейка оставила шов или другую текстуру кожи, это лучше видно на остатке, чем на фото.
""")

code(r"""
def highpass(img, sigma=2.0):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)

# берём лица >= 160 px, у которых кроп x1,3 целиком внутри кадра (иначе увеличение попадёт на серую подложку)
x0, y0, side = square_box(faces["x"], faces["y"], faces["w"], faces["h"], 1.3)
inside = (x0 >= 0) & (y0 >= 0) & (x0 + side <= faces["width"]) & (y0 + side <= faces["height"])
pool = faces[inside & (faces["face_side_px"] >= 160) & (faces["split"] == "Train")]
rows = [r for lab in ["real", "fake"] for _, r in pool[pool["label"] == lab].sample(2, random_state=SEED + 2).iterrows()]
fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.3 * len(rows)))
for row_axes, r in zip(axes, rows):
    img = frame_img(r["split"], r["image_id"])
    m = polygon_mask(r["segmentation"], *img.shape[:2])
    contour = img.copy()
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(contour, cnts, -1, (255, 255, 0), max(1, int(r["face_side_px"] / 120)))
    crop = crop_face(img, r["x"], r["y"], r["w"], r["h"], 1.3, 256)
    mcrop = crop_face(m * 255, r["x"], r["y"], r["w"], r["h"], 1.3, 256)
    inside = np.where(mcrop[128] > 127)[0]
    bx = min(max(int(inside[0]) if len(inside) else 48, 32), 224)       # левая граница маски на средней строке
    zoom = cv2.resize(crop[96:160, bx - 32:bx + 32], (256, 256), interpolation=cv2.INTER_NEAREST)
    for ax, im, t in zip(row_axes, [crop_face(contour, r["x"], r["y"], r["w"], r["h"], 1.3, 256), zoom, highpass(crop)],
                         [f"{r['label'].upper()}: контур маски", "граница маски x4", "высокочастотный остаток"]):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=-20 if im.ndim == 2 else None, vmax=20 if im.ndim == 2 else None)
        ax.set_title(t, fontsize=9, color=PLOT_COLOR[r["label"]] if "контур" in t else "black"); ax.axis("off")
fig.suptitle("Два real (сверху) и два fake (снизу): контур маски, шов крупно, высокочастотный остаток")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** На обычной картинке шов почти не виден, пуассоновское смешивание хорошо прячет границу. В
высокочастотном остатке у fake иногда заметна смена текстуры на границе маски и более «плоская»
текстура внутри. Это гипотеза для частотного анализа в части 2 (шаг 10); числа по высоким частотам
есть в шаге 7.5.
""")

md(r"""
## 4.4 Крайние случаи

Маленькие, тёмные, светлые, повёрнутые в профиль, размытые лица. Для выбора примеров используем
атрибуты, которые подробно объясняются в шаге 5 (здесь они нужны только чтобы найти «хвосты»).
""")

code(r"""
tmp = faces.merge(attr_raw, on=["split", "face_id"], how="left")
tmp["abs_yaw"] = tmp["yaw"].abs()
b48 = tmp[tmp["face_side_px"] >= 48]
groups = [("маленькие (< 24 px)", tmp[tmp["face_side_px"] < 24].sample(5, random_state=SEED)),
          ("самые тёмные", b48.nsmallest(200, "face_L_mean").sample(5, random_state=SEED)),
          ("самые светлые", b48.nlargest(200, "face_L_mean").sample(5, random_state=SEED)),
          ("профиль (|yaw| > 40°)", b48[b48["abs_yaw"] > 40].sample(5, random_state=SEED)),
          ("поза не измерена", b48[~b48["pose_ok"].fillna(False).astype(bool)].sample(5, random_state=SEED)),
          ("самые размытые", b48.nsmallest(200, "sharp_lap").sample(5, random_state=SEED))]
fig, axes = plt.subplots(len(groups), 5, figsize=(12, 2.75 * len(groups)))
for row_axes, (name, sel) in zip(axes, groups):
    for ax, (_, r) in zip(row_axes, sel.iterrows()):
        ax.imshow(crop_of(r, out=128)); ax.axis("off")
        ax.set_title(f"{r['label'].upper()} {r['face_side_px']:.0f}px", fontsize=8, color=PLOT_COLOR[r["label"]], fontweight="bold")
    row_axes[0].text(-8, 64, name, rotation=90, ha="right", va="center", fontsize=9)
fig.suptitle("Крайние случаи (по 5 случайных из каждого «хвоста»)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** Лица < 24 px это пятна без деталей. На самых тёмных лицах почти ничего не видно, на самых светлых
пересвечена кожа. Профили и лица без позы это сильные повороты, закрытые лица и размытие. Самые
размытые лица это мелкие лица, растянутые до кропа, и смаз. Во всех этих «хвостах» есть и real, и fake,
и именно на них модель будет ошибаться чаще всего.
""")

# =====================================================================
# ШАГ 5. ТАБЛИЦА АТРИБУТОВ
# =====================================================================
md(r"""
---
# 5. Таблица атрибутов: каждое лицо как строка чисел

**Зачем.** Чтобы применить к картинкам стандартный EDA (describe, пропуски, выбросы, сравнение групп),
каждое лицо описываем числами: поза, освещение, резкость, тон кожи. Это **инструмент диагностики, а не
вход модели**: модель смотрит на пиксели, а таблица показывает, чем различаются классы помимо подделки.

| Атрибуты | Чем меряем | Как работает | Слабое место |
| --- | --- | --- | --- |
| `yaw`, `pitch`, `roll` (поворот головы влево-вправо, вверх-вниз, наклон к плечу, градусы) | MediaPipe Face Landmarker | ставит 478 точек сетки лица и по ним оценивает поворот головы | на профилях и лицах < 40 px часто не находит лицо или занижает угол |
| `yn_yaw_proxy` | детектор YuNet | смещение носа от середины глаз ÷ расстояние между глазами (0 = анфас) | грубая шкала, нужна как второй независимый прибор |
| `face_L_mean`, `lr_asym`, `bg_L_mean`, `overexp`, `underexp` | светлота L\* (шкала 0…100, близкая к восприятию) по маске лица | средняя светлота лица, разница левой и правой половины, светлота фона, доли пересвеченных и чёрных пикселей | маски real и fake чуть различаются по форме |
| `ita` (светлота кожи, градусы) | по участкам щёк | ITA = arctan((L\* − 50) / b\*) | зависит от света: это светлота кожи **на снимке**, а не демография |
| `sharp_lap`, `noise_est`, `hf_ratio` | кроп рамки 128×128 | резкость (разброс второй производной яркости), шум, доля высоких частот спектра | сильно зависят от размера лица |

Отказ прибора храним как **«не измерено»**, а не заполняем средним: иначе ошибка измерителя спряталась
бы в данных.
""")

code(r"""
df = faces.drop(columns=["segmentation"]).merge(attr_raw, on=["split", "face_id"], how="left", validate="one_to_one")
df = df.merge(frames[["split", "image_id", "bytes", "jpeg_q"]], on=["split", "image_id"], how="left")
df["pose_ok"] = df["pose_ok"].fillna(False).astype(bool)
df["abs_yaw"] = df["yaw"].abs()
df["pose_bin"] = pd.cut(df["abs_yaw"], [0, 15, 45, 90.01], labels=["анфас <15°", "полупрофиль 15-45°", "профиль >45°"], right=False)
df["pose_bin"] = df["pose_bin"].cat.add_categories("не измерено").fillna("не измерено")
df["y_fake"] = (df["label"] == "fake").astype(int)
print(f"Таблица атрибутов: {df.shape[0]:,} строк (лиц) x {df.shape[1]} столбцов")
display(df[["split", "label", "face_side_px", "bbox_frac", "frame_type", "yaw", "pitch", "face_L_mean", "lr_asym", "ita", "sharp_lap", "hf_ratio"]].head())
""")

md(r"""
**Проверка приборов.** Прежде чем верить позе, сравниваем два независимых прибора: yaw MediaPipe и
прокси YuNet. Если оба меряют поворот, они должны быть сильно связаны. Меряем **ρ Спирмена**
(корреляция рангов, −1…+1; 0 = нет монотонной связи): она подходит, потому что прокси связан с углом
нелинейно. И смотрим глазами лица, упорядоченные по yaw.
""")

code(r"""
ok = df[df["pose_ok"] & df["yn_ok"].fillna(False).astype(bool)]
rho = spearmanr(ok["yaw"], ok["yn_yaw_proxy"])[0]
fig = plt.figure(figsize=(17, 4.4))
ax0 = fig.add_axes([0.03, 0.12, 0.22, 0.75])
q = ok.groupby(pd.cut(ok["yaw"], np.arange(-60, 61, 5)), observed=True)["yn_yaw_proxy"].median()
ax0.plot([i.mid for i in q.index], q.values, marker="o")
ax0.set_xlabel("yaw MediaPipe, °"); ax0.set_ylabel("медиана прокси YuNet"); ax0.set_title(f"Приборы согласны: ρ = {rho:.2f}")
edges = [-60, -45, -30, -15, -5, 5, 15, 30, 45, 60]
for k in range(len(edges) - 1):
    sel = df[df["pose_ok"] & df["yaw"].between(edges[k], edges[k + 1]) & (df["face_side_px"] >= 80)]
    ax = fig.add_axes([0.28 + k * 0.08, 0.15, 0.075, 0.7]); ax.axis("off")
    if len(sel):
        r = sel.sample(1, random_state=SEED).iloc[0]
        ax.imshow(crop_of(r, out=128)); ax.set_title(f"yaw {r['yaw']:.0f}°", fontsize=8)
plt.show()
""")

md(r"""
**Что видим.** Два независимых прибора согласны: ρ Спирмена между yaw MediaPipe и прокси YuNet **0,83**, зависимость
монотонная во всём диапазоне ±60°. Знак угла соответствует картинке: при yaw < 0 голова повёрнута к
левому краю кадра, при yaw > 0 к правому. Позе MediaPipe можно доверять там, где она измерена.
Слабое место: углы больше ~50° MediaPipe почти не выдаёт (99% значений |yaw| ниже 45°), сильные профили
у него становятся пропусками (6.1).
""")

code(r"""
# Сохраняем таблицу атрибутов для части 2
df.to_parquet(RESULTS / "attributes.parquet", index=False)
print("Сохранено: results/attributes.parquet", f"({len(df):,} строк, {df.shape[1]} столбцов)")
""")

# =====================================================================
# ШАГ 6. ОДНОМЕРНЫЙ АНАЛИЗ
# =====================================================================
md(r"""
---
# 6. Одномерный анализ: распределения, пропуски, выбросы

**Зачем.** Прежде чем сравнивать real и fake (шаг 7), нужно понять каждый атрибут отдельно: масштаб,
хвосты, пропуски. Иначе сравнения исказят выбросы и неслучайные пропуски.
""")

code(r"""
key = ["face_side_px", "bbox_frac", "abs_yaw", "pitch", "face_L_mean", "lr_asym", "ita", "sharp_lap", "noise_est", "hf_ratio"]
desc = df[key].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
desc["пропуски"] = df[key].isna().mean()
display(desc.style.format(precision=3).format({"count": "{:,.0f}", "пропуски": "{:.1%}"}))

plot_cols = [("face_side_px", True), ("bbox_frac", True), ("abs_yaw", False), ("pitch", False), ("face_L_mean", False),
             ("lr_asym", False), ("ita", False), ("sharp_lap", True), ("noise_est", True), ("hf_ratio", True)]
d0 = df[df["split"] == "Train"]
fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))
for ax, (c, logx) in zip(axes.ravel(), plot_cols):
    v = d0[c].dropna(); v = v[v > 0] if logx else v
    lo_, hi_ = v.quantile(0.005), v.quantile(0.995)
    bins = np.logspace(np.log10(lo_), np.log10(hi_), 50) if logx else np.linspace(lo_, hi_, 50)
    for lab in ["real", "fake"]:
        x = d0.loc[d0["label"] == lab, c].dropna()
        ax.hist(x, bins=bins, density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: медиана {x.median():.3g}")
    if logx:
        ax.set_xscale("log")
    ax.set_title(c); ax.legend(fontsize=7)
fig.suptitle("Распределения атрибутов в Train по классам (лог-шкала у скошенных)", fontsize=12)
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.**

- Размер лица сильно скошен: медиана 94 px, но от 21 px (p1) до 365 px (p99). Лицо занимает в среднем
  около 1% кадра.
- |yaw| медиана 9°, 99% лиц в пределах 45°; pitch почти симметричен около 0.
- Светлота лица L\* медиана 52 из 100, от 16 до 81 (p1–p99); ITA медиана 18°.
- Резкость, шум и доля высоких частот скошены вправо (среднее заметно больше медианы).
- Пропуски: поза 2,3%, ITA 5,2%, светлота 0,2%, остальное меньше 1%.
- На гистограммах Train fake крупнее, чаще повёрнуты и с большим шумом и высокими частотами.
""")

md(r"""
## 6.1 Пропуски позы: случайны ли они?

Поза и ITA пустые там, где MediaPipe не нашёл лицо. Возможны три механизма пропусков: **MCAR**
(совершенно случайно), **MAR** (зависит от того, что мы видим, например от размера лица) и **MNAR**
(зависит от самого пропущенного значения: позы нет *потому что* лицо в профиль). При MNAR выкидывать
пропуски нельзя: из выборки уйдут именно трудные лица. Проверяем тремя способами: (1) доля пропусков
по размеру лица; (2) повёрнуты ли лица без позы по независимому прибору YuNet; (3) связан ли пропуск с
меткой, через **V Крамера** (сила связи двух категорий, 0…1: < 0,1 слабая, > 0,3 сильная).
""")

code(r"""
def cramers_v(a, b):
    t = pd.crosstab(a, b)
    return np.sqrt(chi2_contingency(t, correction=False)[0] / (t.values.sum() * (min(t.shape) - 1))) if min(t.shape) > 1 else np.nan

df["pose_missing"] = ~df["pose_ok"]
by_size = df.groupby(["size_bin", "label"], observed=True)["pose_missing"].mean().unstack()
by_size["V Крамера (пропуск ~ метка)"] = [cramers_v(g["pose_missing"], g["label"]) for _, g in df.groupby("size_bin", observed=True)]
by_size["лиц"] = df.groupby("size_bin", observed=True).size()
display(by_size.style.format({"real": "{:.1%}", "fake": "{:.1%}", "V Крамера (пропуск ~ метка)": "{:.3f}", "лиц": "{:,.0f}"}))
print("Доля пропусков позы по сплитам и классам:", df.groupby(["split", "label"])["pose_missing"].mean().round(4).to_dict())
print(f"V Крамера (пропуск ~ метка) по всем лицам: {cramers_v(df['pose_missing'], df['label']):.3f}")

fig, ax = plt.subplots(figsize=(7, 3.6))
sub = df[(df["face_side_px"] >= 64) & df["yn_ok"].fillna(False).astype(bool)]
for miss, col, name in [(False, "#2a78d6", "поза измерена"), (True, "#eb6834", "поза НЕ измерена")]:
    v = sub.loc[sub["pose_missing"] == miss, "yn_yaw_proxy"].abs().clip(upper=1.5)
    ax.hist(v, bins=np.linspace(0, 1.5, 40), density=True, histtype="step", lw=2, color=col, label=f"{name}: медиана {v.median():.2f}")
ax.set_xlabel("|прокси поворота YuNet| (0 = анфас), лица >= 64 px"); ax.legend()
ax.set_title("Где MediaPipe не дал позу, лица повёрнуты сильнее (MNAR)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.**

- Пропуски позы почти целиком сосредоточены в **лицах < 32 px**: там позы нет у 61% real и 41% fake;
  у лиц 32–64 px 2–3%, у крупных меньше 1%. Это зависимость от наблюдаемого размера (MAR).
- У лиц ≥ 64 px без позы прокси поворота YuNet в 5 раз больше (медиана 0,55 против 0,10): MediaPipe
  отказывает **именно на повёрнутых лицах**. Это MNAR: пропуск зависит от самой пропущенной позы.
- Связь «пропуск ↔ метка» в целом слабая (V Крамера 0,02), но среди лиц < 32 px умеренная (0,20).

**Что это значит.** Пропуски не случайны: выкинув их, мы теряем профили и мелкие лица, а в выводах о
позе будет не хватать самых трудных случаев. Сам факт «MediaPipe не нашёл лицо» подсказывает метку у
мелких лиц.

**Решение.** Не заполняем пропуски (импутация позы бессмысленна), храним категорию «не измерено».
Выводы о позе относятся к 97,7% лиц, где она измерена, и это пишем явно. Мелкие лица исключены (3.5),
поэтому связь пропуска с меткой в рабочей выборке пренебрежима.
""")

md(r"""
## 6.2 Невозможные значения и выбросы

**Невозможные значения** (аналог «отрицательного возраста»): углы за ±90°, светлота вне 0…100, ITA вне
±90°, полностью однотонное лицо. **Выбросы** ищем правилом IQR (Тьюки): значение дальше 1,5 межквартильных
размахов от квартилей; для размера и резкости в лог-шкале. В фотографиях выброс обычно означает
реальные условия съёмки (очень тёмное фото), поэтому удаляем только явный брак.
""")

code(r"""
rules = {"|yaw|, |pitch| или |roll| > 90°": (df[["yaw", "pitch", "roll"]].abs() > 90).any(axis=1),
         "L* лица вне 0..100": ~df["face_L_mean"].between(0, 100) & df["face_L_mean"].notna(),
         "ITA вне -90..90": df["ita"].abs() > 90,
         "лицо однотонное (разброс L* < 1)": df["face_L_std"] < 1}
display(pd.Series({k: int(v.sum()) for k, v in rules.items()}, name="нарушений").to_frame())

def iqr_out(x, log=False):
    v = np.log10(x.clip(lower=1e-9)) if log else x
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    return (v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))
out = pd.DataFrame({c: df.assign(o=iqr_out(df[c].dropna(), lg).astype(float).reindex(df.index)).groupby("label")["o"].mean()
                    for c, lg in [("face_side_px", True), ("sharp_lap", True), ("face_L_mean", False), ("lr_asym", False), ("noise_est", True)]}).T
out.columns = ["доля выбросов у fake", "доля выбросов у real"]
display(out.style.format("{:.1%}"))

big = df[df["face_side_px"] >= 48]
sel = [("тёмные", big.nsmallest(4, "face_L_mean")), ("светлые", big.nlargest(4, "face_L_mean")),
       ("сверхрезкие", big.nlargest(4, "sharp_lap")), ("шумные", big.nlargest(4, "noise_est"))]
fig, axes = plt.subplots(2, 8, figsize=(16, 4.6))
for k, (name, g) in enumerate(sel):
    for m, (_, r) in enumerate(g.iterrows()):
        ax = axes[m // 2, k * 2 + m % 2]
        ax.imshow(crop_of(r, out=128)); ax.axis("off"); ax.set_title(f"{name}: {r['label']}", fontsize=8, color=PLOT_COLOR[r["label"]])
fig.suptitle("Выбросы по IQR: реальные условия съёмки, а не брак")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** Невозможных значений нет; однотонных лиц 9, все крошечные (5–33 px), это брак, их исключаем вместе с
лицами < 32 px. Выбросов по IQR мало (размер 1%, резкость 2%) кроме асимметрии света (6–7%: сильный
боковой свет встречается часто), и доли выбросов у real и fake одинаковы. На картинках выбросы это
реальные условия: ночные фото, засветка, вспышка. **Решение:** выбросы оставляем, это трудные, но
настоящие случаи.
""")

# =====================================================================
# ШАГ 7. ВОПРОСЫ СО ВСТРЕЧИ
# =====================================================================
md(r"""
---
# 7. Вопросы со встречи: лицо и фон, угол, анфас, освещение

Каждый вопрос в двух смыслах: **покрытие** (какие условия есть в данных, на что модель сможет
обобщаться) и **смещение** (различаются ли условия у real и fake, может ли модель на них «списать»).

### Как меряем смещение

1. Берём случайное fake-лицо и случайное real-лицо. **A = P(значение у fake > значения у real)**.
   Это **ROC-AUC** признака: как хорошо этот признак сам по себе отличал бы fake от real. 0,5 = никак,
   1 = идеально.
2. Направление не важно (модель выучит и обратную связь), поэтому берём **симметричный AUC =
   max(A, 1 − A)**, от 0,5 до 1. Шкала: ≤ 0,55 пренебрежимо, 0,55–0,65 слабый, 0,65–0,75 заметный,
   > 0,75 сильный шорткат.
3. **Cliff's δ = 2A − 1** (от −1 до +1): та же информация со знаком; |δ| < 0,15 пренебрежимо, ≥ 0,47 большой.
4. AUC не видит различия **формы** распределений при равных медианах, поэтому добавляем **KS D**:
   максимальная разница накопленных распределений (0…1).

p-value не используем: при сотне тысяч лиц любое микроскопическое различие «значимо».
Интервалы AUC считаем бутстрэпом **по сценам** (`scene_id`): лица одного кадра зависимы, и обычный
бутстрэп дал бы слишком узкий интервал.
""")

code(r"""
def auc_fake_gt_real(x, y):
    fake, real = x[y == 1], x[y == 0]
    return mannwhitneyu(fake, real, alternative="two-sided").statistic / (len(fake) * len(real))

def effect_table(data, col, by=None):
    rows = []
    for key, g in (data.groupby(by, observed=True) if by else [("все", data)]):
        g = g[[col, "y_fake"]].dropna()
        if g["y_fake"].nunique() < 2:
            continue
        a = auc_fake_gt_real(g[col].to_numpy(), g["y_fake"].to_numpy())
        f, r = g.loc[g["y_fake"] == 1, col], g.loc[g["y_fake"] == 0, col]
        rows.append({"группа": key, "n real": len(r), "n fake": len(f), "медиана real": r.median(), "медиана fake": f.median(),
                     "AUC sym": max(a, 1 - a), "Cliff δ": 2 * a - 1, "KS D": ks_2samp(f, r).statistic})
    return pd.DataFrame(rows)

def scene_bootstrap_auc(data, col, n_boot=100):
    # 95% интервал AUC: пересэмплируем целые сцены; строки отсортированы по сцене, сцену задают начало и длина блока
    g = data[[col, "y_fake", "scene_id"]].dropna().sort_values("scene_id")
    x, y = g[col].to_numpy(), g["y_fake"].to_numpy()
    _, starts, lengths = np.unique(g["scene_id"].to_numpy(), return_index=True, return_counts=True)
    r, vals = np.random.default_rng(SEED), []
    for _ in range(n_boot):
        pick = r.integers(0, len(starts), len(starts))
        ln = lengths[pick]
        idx = np.repeat(starts[pick], ln) + np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
        a = auc_fake_gt_real(x[idx], y[idx]); vals.append(max(a, 1 - a))
    return np.percentile(vals, [2.5, 97.5])

def fmt_effects(t):
    return t.style.format({"n real": "{:,.0f}", "n fake": "{:,.0f}", "медиана real": "{:.4g}", "медиана fake": "{:.4g}",
                           "AUC sym": "{:.3f}", "Cliff δ": "{:+.3f}", "KS D": "{:.3f}"}).background_gradient(subset=["AUC sym"], cmap="Oranges", vmin=0.5, vmax=0.8)
""")

md(r"""
## 7.1 Лицо и фон

`bbox_frac` = доля кадра, которую занимает рамка лица (0…1): «сколько фона вокруг». `face_side_px` =
сторона лица в пикселях: «сколько деталей видно». Поскольку все кадры около 1024 px, эти величины почти
однозначно связаны.

### (а) Покрытие
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
bins = np.logspace(-5, 0, 70)
for s in SPLITS:
    v = df.loc[df["split"] == s, "bbox_frac"]
    axes[0].hist(v, bins=bins, density=True, histtype="step", lw=2, color=SPLIT_COLOR[s], label=f"{s}: медиана {v.median():.2%}")
axes[0].set_xscale("log"); axes[0].set_xlabel("доля кадра под лицом (лог)"); axes[0].legend()
axes[0].set_title("Лицо занимает от 0,01% до половины кадра; в Val лица крупнее")
hb = axes[1].hexbin(df["cx"], df["cy"], gridsize=40, cmap="Blues", bins="log", extent=(0, 1, 0, 1))
axes[1].invert_yaxis(); axes[1].set_xlabel("центр лица по x (0 = левый край)"); axes[1].set_ylabel("по y (0 = верх)")
axes[1].set_title("Где в кадре лица: верхняя половина, ближе к центру"); plt.colorbar(hb, ax=axes[1], label="лиц (лог)")
plt.tight_layout(); plt.show()
""")

md(r"""
### (б) Смещение и парадокс Симпсона

В шаге 1.5 fake в Train оказались крупнее. Проверяем на трёх уровнях: весь сплит → только смешанные
кадры → внутри одного кадра (отношение среднего размера fake к среднему размеру real на том же фото).
**Парадокс Симпсона**: если на уровне подгрупп знак эффекта меняется, то общий эффект создан составом
групп, а не самим классом.
""")

code(r"""
display(Markdown("**Сторона лица real vs fake: весь сплит**")); display(fmt_effects(effect_table(df, "face_side_px", by="split")))
display(Markdown("**Только смешанные кадры**")); display(fmt_effects(effect_table(df[df["frame_type"] == "mixed"], "face_side_px", by="split")))
per_frame = df[df["frame_type"] == "mixed"].groupby(["split", "image_id", "label"])["face_side_px"].mean().unstack()
per_frame["ratio"] = per_frame["fake"] / per_frame["real"]
pr = per_frame.groupby("split")["ratio"].agg(["median", lambda r: (r < 1).mean(), "size"]).loc[SPLITS]
pr.columns = ["медиана отношения fake / real на одном кадре", "доля кадров, где fake мельче", "смешанных кадров"]
display(Markdown("**Внутри одного кадра**")); display(pr.style.format({pr.columns[0]: "{:.3f}", pr.columns[1]: "{:.1%}", pr.columns[2]: "{:,.0f}"}))
rows = []
for s in SPLITS:
    g = df[df["split"] == s]
    a = auc_fake_gt_real(g["face_side_px"].to_numpy(), g["y_fake"].to_numpy())
    lo_, hi_ = scene_bootstrap_auc(g, "face_side_px")
    rows.append({"сплит": s, "AUC sym размера лица": max(a, 1 - a), "95% ДИ (бутстрэп по сценам)": f"[{lo_:.3f}; {hi_:.3f}]"})
display(pd.DataFrame(rows).style.format({"AUC sym размера лица": "{:.3f}"}))
""")

code(r"""
# Откуда берётся парадокс: состав. Слева: из каких кадров лица каждого класса; справа: размер лиц в кадрах каждого типа
ct = df[df["split"] == "Train"].groupby(["label", "frame_type"]).agg(n=("face_id", "size"), med=("face_side_px", "median")).reset_index()
ct["share"] = ct["n"] / ct.groupby("label")["n"].transform("sum")
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, val, title in [(axes[0], "share", "Train: откуда лица каждого класса"), (axes[1], "med", "Train: медиана стороны лица, px")]:
    for j, lab in enumerate(["real", "fake"]):
        c = ct[ct["label"] == lab].set_index("frame_type").reindex(["all_real", "mixed", "all_fake"])
        ax.bar(np.arange(3) + (j - 0.5) * 0.38, c[val], 0.38, color=PLOT_COLOR[lab], label=lab)
    ax.set_xticks(range(3), ["все real", "смешанный", "все fake"]); ax.set_title(title); ax.legend()
overall = df[df["split"] == "Train"].groupby("label")["face_side_px"].median()
for lab in ["real", "fake"]:
    axes[1].axhline(overall[lab], color=PLOT_COLOR[lab], ls="--", lw=1)
axes[1].text(2.45, overall["fake"], " fake в целом", color=PLOT_COLOR["fake"], fontsize=8, va="bottom")
axes[1].text(2.45, overall["real"], " real в целом", color=PLOT_COLOR["real"], fontsize=8, va="top")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** **Покрытие.** Лицо занимает от сотых долей процента до половины кадра. Медиана доли кадра: Train 0,8%,
Test-Dev 2,8%, Val 4,9%; 95-й перцентиль 3,6% / 13,6% / 15,2%. Лица в основном в верхней половине
кадра, ближе к центру. **В Train преобладают мелкие лица в широком контексте, в Val и Test-Dev крупные.**

**Смещение и парадокс Симпсона.**
- Весь сплит: fake крупнее, AUC размера лица 0,573 [0,570; 0,577] в Train и 0,607 [0,602; 0,613] в
  Test-Dev (слабый шорткат), в Val 0,512 (нет).
- Только смешанные кадры: эффект **исчезает** (AUC 0,506 Train, 0,511 Test-Dev), а в Val **меняет знак**:
  fake мельче (δ = −0,17).
- Внутри одного кадра fake мельче соседа-real в 70–74% кадров, медиана отношения 0,83–0,87.
- Причина видна на графике состава: 28% fake Train приходят из кадров «все fake», где 2 крупных лица,
  а real почти все из групповых фото с мелкими лицами.

**Что это значит.** Общий вывод «fake крупнее» создан **составом кадров**: какие фото выбирали для
подмены, а не тем, что подменённое лицо больше. А «fake мельче соседа» почти целиком объясняется тем,
что рамка fake туже рамки real того же лица (3.4: площадь 0,87). Реального различия размеров внутри
кадра, по-видимому, нет.

**Решение.** Кропы по детектору (3.4) убирают артефакт рамки. Для обучения выравниваем распределение
размера лица и числа лиц на кадре между классами (сэмплирование по бинам), метрики отчитываем по бинам
размера. Эксперимент «лицо и фон» (кропы ×1,3 / ×2,0 / весь кадр) в части 2 делаем на смешанных кадрах
и с закрашенными соседями.
""")

md(r"""
## 7.2 Угол поворота головы и 7.3 «только анфас?»

Бины по |yaw|: **анфас** < 15°, **полупрофиль** 15–45°, **профиль** > 45°, плюс «не измерено».
Вывод по бину делаем, только если в нём ≥ 200 лиц каждого класса (иначе интервал для AUC шире ±0,03).
""")

code(r"""
okp = df[df["pose_ok"]]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
hb = axes[0].hexbin(okp["yaw"], okp["pitch"], gridsize=60, bins="log", cmap="Blues", extent=(-70, 70, -50, 50))
for v in (-45, -15, 15, 45):
    axes[0].axvline(v, color="gray", lw=0.8, ls=":")
axes[0].set_xlabel("yaw, °"); axes[0].set_ylabel("pitch, °"); axes[0].set_title("Позы yaw x pitch: почти все в пределах ±45°")
plt.colorbar(hb, ax=axes[0], label="лиц (лог)")
for lab in ["real", "fake"]:
    v = okp.loc[okp["label"] == lab, "abs_yaw"]
    axes[1].hist(v, bins=np.linspace(0, 70, 71), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: медиана {v.median():.1f}°")
axes[1].set_xlabel("|yaw|, °"); axes[1].legend(); axes[1].set_title("|yaw| по классам")
plt.tight_layout(); plt.show()

pb = pd.crosstab([df["split"], df["label"]], df["pose_bin"], normalize="index").loc[SPLITS]
display(Markdown("**Доли бинов позы**")); display(pb.style.format("{:.1%}"))
cnt = pd.crosstab([df["split"], df["pose_bin"]], df["label"]).loc[SPLITS]
cnt["выводы допустимы (>= 200 на класс)"] = cnt[["real", "fake"]].min(axis=1) >= 200
display(cnt)
print("V Крамера (бин позы ~ метка):", {s: round(cramers_v(g["pose_bin"].astype(str), g["label"]), 3) for s, g in df.groupby("split")})
display(fmt_effects(effect_table(okp, "abs_yaw", by="split")))
""")

code(r"""
bins_names = ["анфас <15°", "полупрофиль 15-45°", "профиль >45°", "не измерено"]
fig, axes = plt.subplots(len(bins_names), 6, figsize=(13, 9.2))
for row_axes, b in zip(axes, bins_names):
    sel = [r for lab in ["real", "fake"] for _, r in df[(df["pose_bin"] == b) & (df["label"] == lab) & (df["face_side_px"] >= 64)].sample(3, random_state=SEED).iterrows()]
    for ax, r in zip(row_axes, sel):
        ax.imshow(crop_of(r, out=128)); ax.axis("off")
        ax.set_title(f"{r['label'].upper()} " + ("" if pd.isna(r["yaw"]) else f"{r['yaw']:.0f}°"), fontsize=8, color=PLOT_COLOR[r["label"]])
    row_axes[0].text(-10, 64, b, rotation=90, ha="right", va="center", fontsize=9)
fig.suptitle("Примеры по бинам позы (3 real + 3 fake в ряду)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.**

- **Покрытие:** анфас 60–75%, полупрофиль 23–36%, профиль (> 45°) всего 0,6–1,4%, «не измерено»
  0,5–3%. В Val и Test-Dev профилей меньше 200 на класс, выводы по профилям там делать нельзя.
- **Смещение:** fake чаще в полупрофиль (Train 35,8% против 23,1% у real), медиана |yaw| 11,2° против
  7,7°, AUC 0,56–0,59 (слабый), V Крамера 0,10–0,15. Внутри смешанных кадров то же (полупрофиль 34,5%
  против 23,1%).
- Проверка на парах (7.5): у одного и того же лица до и после подмены |yaw| почти не меняется. Значит,
  это **отбор**: для подмены чаще выбирали повёрнутые лица, а не ошибка прибора на сгенерированных лицах.

**Решение.** Метрики модели всегда по бинам позы. Рабочий диапазон сервиса анфас и полупрофиль, на
профилях ответ «недостаточно данных». В части 2 выравниваем позу между классами вместе с размером.

### 7.3 «Только анфас?»

**Нет, не только анфас.** Анфас около двух третей лиц, полупрофиль около трети, но **профилей почти нет**
(≈ 1%), и часть настоящих профилей вообще не измерена (MediaPipe отказывает на них, 6.1). Скорее всего,
фильтр пригодности авторов отсеивал сильно повёрнутые лица. Модель, обученная на OpenForensics, на
профилях будет работать вслепую.
""")

md(r"""
## 7.4 Освещение

Свет мы не контролируем (в отличие от студийных датасетов вроде DeeperForensics), только измеряем.
Поэтому главный инструмент это **стратификация**: метрики модели будем считать по третям светлоты лица.
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for lab in ["real", "fake"]:
    v = df.loc[df["label"] == lab, "face_L_mean"]
    axes[0].hist(v, bins=np.linspace(0, 100, 60), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: медиана {v.median():.1f}")
    w = df.loc[df["label"] == lab, "lr_asym"].clip(-40, 40)
    axes[1].hist(w, bins=np.linspace(-40, 40, 60), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: |Δ| > 10 у {(w.abs() > 10).mean():.0%}")
axes[0].set_xlabel("светлота лица L* (0 = чёрный, 100 = белый)"); axes[0].legend(); axes[0].set_title("Светлота лица")
axes[1].set_xlabel("L* слева - L* справа"); axes[1].legend(); axes[1].set_title("Боковой свет")
hb = axes[2].hexbin(df["bg_L_mean"], df["face_L_mean"], gridsize=50, bins="log", cmap="Blues", extent=(0, 100, 0, 100))
axes[2].plot([0, 100], [0, 100], color="k", lw=0.8, ls="--")
axes[2].set_xlabel("L* фона вокруг лица"); axes[2].set_ylabel("L* лица"); axes[2].set_title("Свет лица следует за светом сцены")
plt.colorbar(hb, ax=axes[2], label="лиц (лог)")
plt.tight_layout(); plt.show()

light = pd.concat([effect_table(df, c, by="split").assign(признак=c) for c in ["face_L_mean", "lr_asym", "bg_L_mean", "ita"]], ignore_index=True)
display(Markdown("**Смещение световых признаков: весь сплит**")); display(fmt_effects(light.set_index(["признак", "группа"])))
light_mx = pd.concat([effect_table(df[df["frame_type"] == "mixed"], c, by="split").assign(признак=c) for c in ["face_L_mean", "ita"]], ignore_index=True)
display(Markdown("**Только смешанные кадры** (свет и камера у real и fake общие)")); display(fmt_effects(light_mx.set_index(["признак", "группа"])))
print(f"ρ Спирмена ITA ~ L* лица: {spearmanr(df['ita'], df['face_L_mean'], nan_policy='omit')[0]:.2f} "
      f"(ITA почти полностью следует за светом снимка)")
""")

code(r"""
df["light_tercile"] = pd.qcut(df["face_L_mean"], 3, labels=["тёмные", "средние", "светлые"])
fig, axes = plt.subplots(3, 6, figsize=(13, 7))
for row_axes, t in zip(axes, ["тёмные", "средние", "светлые"]):
    sel = [r for lab in ["real", "fake"] for _, r in df[(df["light_tercile"] == t) & (df["label"] == lab) & (df["face_side_px"] >= 64)].sample(3, random_state=SEED).iterrows()]
    for ax, r in zip(row_axes, sel):
        ax.imshow(crop_of(r, out=128)); ax.axis("off")
        ax.set_title(f"{r['label'].upper()} L*={r['face_L_mean']:.0f}", fontsize=8, color=PLOT_COLOR[r["label"]])
    row_axes[0].text(-10, 64, t, rotation=90, ha="right", va="center", fontsize=10)
fig.suptitle("Трети по светлоте лица (3 real + 3 fake в ряду)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.**

- **Покрытие:** светлота лица от очень тёмных до засвеченных (L\* от 16 до 81, p1–p99), медиана 52;
  выраженный боковой свет (|Δ| > 10) у 17–18% лиц. Свет лица следует за светом сцены.
- **Смещение:** fake чуть светлее (медиана L\* 52,6 против 50,3 в Train), AUC 0,55–0,56 на границе
  «пренебрежимо / слабый»; внутри смешанных кадров почти то же (0,54–0,55). Боковой свет и свет фона
  не различаются (AUC 0,51–0,53).
- На парах (7.5) у одного лица подмена светлоту не повышает (fake светлее только в 40% пар), значит,
  это тоже **отбор**: подменяли чуть более светлые лица.
- ITA связан со светлотой снимка почти полностью (ρ = 0,84) и смещён слабо (AUC 0,51–0,53). Как мера
  тона кожи ITA здесь ненадёжен: он меряет в первую очередь свет.

**Решение.** Свет нельзя контролировать, поэтому метрики модели стратифицируем по третям светлоты лица.
Для вопросов справедливости по тону кожи нужна ручная разметка выборки, ITA для этого недостаточно.
""")

md(r"""
## 7.5 Остальные атрибуты: общий «радар» смещений

Тот же симметричный AUC для всех атрибутов во всех сплитах. Это одномерный обзор: многомерный
шорткат-тест (модель на всех атрибутах сразу) будет в части 2.
""")

code(r"""
radar_cols = ["face_side_px", "bbox_frac", "mask_frac_of_bbox", "cx", "cy", "n_faces_in_frame", "abs_yaw", "pitch", "roll",
              "face_L_mean", "face_L_std", "bg_L_mean", "lr_asym", "ita", "sharp_lap", "noise_est", "hf_ratio"]
radar = []
for c in radar_cols:
    for s in SPLITS:
        g = df[df["split"] == s][[c, "y_fake"]].dropna()
        a = auc_fake_gt_real(g[c].to_numpy(), g["y_fake"].to_numpy())
        radar.append({"признак": c, "сплит": s, "AUC sym": max(a, 1 - a)})
piv = pd.DataFrame(radar).pivot(index="признак", columns="сплит", values="AUC sym")[SPLITS].sort_values("Train", ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(piv.values, cmap="Oranges", vmin=0.5, vmax=0.8, aspect="auto")
ax.set_xticks(range(len(SPLITS)), SPLITS); ax.set_yticks(range(len(piv)), piv.index)
for (i, j), v in np.ndenumerate(piv.values):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.7 else "black")
plt.colorbar(im, ax=ax, label="симметричный AUC (0,5 = нет связи)"); ax.set_title("Какие атрибуты сами по себе подсказывают метку")
plt.tight_layout(); plt.show()

inner = pd.concat([effect_table(df[df["split"] == "Train"], c, by="size_bin").assign(признак=c) for c in ["sharp_lap", "hf_ratio", "noise_est"]])
display(Markdown("**Резкость, шум и высокие частоты внутри бинов размера лица (Train)**"))
display(fmt_effects(inner.set_index(["признак", "группа"])))
""")

md(r"""
### Отбор или след генератора? Проверка на парах «одно лицо до и после подмены»

Различие real и fake в атрибуте может иметь две причины:
- **отбор**: для подмены чаще выбирали определённые лица (крупные, повёрнутые, светлые), а сама подмена
  атрибут не меняет;
- **след генератора**: подмена сама меняет атрибут (например, делает кожу глаже).

Разделить их помогают пары из шага 2.3: одно и то же лицо в одной копии настоящее, в другой подменено.
Если в паре атрибут не меняется, а между классами в целом различие есть, это отбор. Если меняется в
паре, это след генератора.
""")

code(r"""
pairs_df = df[df["face_src_id"].isin(mixed_src)]
cols = ["abs_yaw", "pitch", "face_L_mean", "ita", "sharp_lap", "noise_est", "hf_ratio"]
pr_r = pairs_df[pairs_df["label"] == "real"].groupby("face_src_id")[cols].mean()
pr_f = pairs_df[pairs_df["label"] == "fake"].groupby("face_src_id")[cols].mean()
both_ = pr_r.index.intersection(pr_f.index)
d = pr_f.loc[both_] - pr_r.loc[both_]
check = pd.DataFrame({"медиана (fake - real) в паре": d.median(), "доля пар, где у fake больше": (d > 0).mean(),
                      "AUC sym по всему Train": [piv.loc[c, "Train"] if c in piv.index else np.nan for c in cols]})
print(f"Пар: {len(both_):,}")
check.style.format({"медиана (fake - real) в паре": "{:+.3f}", "доля пар, где у fake больше": "{:.1%}", "AUC sym по всему Train": "{:.3f}"})
""")

md(r"""
**Что видим.**

- **Сильнее всего метку подсказывают не свойства лица, а контекст и текстура.** Число лиц на кадре:
  AUC 0,70 в Train (заметный шорткат), 0,66 в Test-Dev. Шум в кропе: 0,67 / 0,65 / 0,71, внутри бина
  64–128 px до 0,77. Доля высоких частот: 0,65 / 0,60 / 0,64.
- Слабые (0,55–0,61): резкость, |yaw|, размер лица, положение по вертикали, разброс светлоты.
- Пренебрежимые (≤ 0,55): свет фона, асимметрия света, roll, ITA, положение по горизонтали, доля маски.
- Проверка на парах: |yaw| и светлота подменой почти не меняются (отбор). Высокие частоты выше у fake
  в 67% пар, шум в 58%, резкость ниже у fake в 66% пар, то есть подмена меняет текстуру. Но эти три
  атрибута считаются по кропу **рамки**, а рамка fake в паре меньше (3.4), поэтому для них парное
  сравнение не чистое: точно сравнить можно только по одному окну, это шаг 9 части 2.

**Что это значит.** Число лиц на кадре это шорткат контекста (групповое фото = real). Шум и высокие
частоты это, скорее всего, **след генератора** (текстура GAN-лица отличается от камерной), то есть
полезный сигнал. Но он специфичен для генератора 2021 года и на других датасетах может не работать.

## 7.6 Ответы на вопросы со встречи

| Вопрос | Покрытие: что есть в данных | Смещение real ↔ fake | Что делаем |
| --- | --- | --- | --- |
| **Лицо и фон** | лицо 0,01–50% кадра; Train в основном мелкие лица (медиана 0,8% кадра), Val и Test-Dev крупные (2,8–4,9%) | fake «крупнее» в целом (AUC 0,57–0,61), но внутри кадров эффекта нет: это состав кадров и артефакт рамки (парадокс Симпсона) | кропы по детектору; выравнивание размера и числа лиц на кадре; метрики по бинам размера; эксперимент с контекстом с закрашенными соседями |
| **Угол** | анфас ~2/3, полупрофиль ~1/3, профили ≈ 1% | fake чаще в полупрофиль (AUC 0,56–0,59), это отбор лиц для подмены | метрики по бинам позы; выравнивание позы |
| **Только анфас?** | нет, но профилей почти нет, а часть их не измерена | нет | профили = «недостаточно данных» |
| **Освещение** | весь диапазон от тёмных до засвеченных; боковой свет у 17–18% | fake чуть светлее (AUC 0,55), это отбор | метрики по третям светлоты; ITA не использовать как тон кожи |
""")

# =====================================================================
# ИТОГ
# =====================================================================
md(r"""
---
# Итог части 1

### Главные выводы

1. **Данные целы, тест честный.** Файлы читаются, все кадры одного формата (1024 px, JPEG 100, без EXIF),
   так что формат файла шорткатом быть не может. Копий одного фото между сплитами нет; утечка той же
   сцены или того же человека 0,06–0,12% кадров.
2. **Так устроен датасет:** ~45 тыс. исходных фото, большинство использовано дважды с разными подменами,
   копии внутри одного сплита. Отсюда 16,7 тыс. пар «оригинал → подделка» и 27% повторов real-лиц.
3. **Сплиты не похожи друг на друга:** доля real 56% / 31% / 42%, лица в Val и Test-Dev в 2–2,6 раза
   крупнее, в Val 98% кадров с двумя лицами.
4. **Real и fake различаются помимо подделки,** но в основном из-за того, *какие* лица выбирали для
   подмены (крупнее, чаще в полупрофиль, чуть светлее, из фото на двоих), а не из-за самой подмены.
5. **Самый сильный текстурный сигнал (шум, высокие частоты) похож на след генератора.** Он полезен
   внутри датасета, но может не переноситься на современные генераторы.

### Опасные моменты для обучения

> 1. **Рамка fake туже рамки real того же лица** (в 95% пар). Кроп по разметке кадрирует классы
>    по-разному. → Кропы строить по детектору лиц.
> 2. **Число лиц на кадре предсказывает метку** (AUC 0,70): групповое фото означает real. → Выравнивать
>    и проверять в шорткат-тесте.
> 3. **Копии одного фото внутри Train** (70% кадров). → Любое деление Train только по `source_id`.
> 4. **Чужое лицо с другой меткой в кропе:** 21% real в Val. → Убрать из обучения, метрики с ними и без.
> 5. **Лица < 32 px:** подделки не видно, а классы различаются «чёткостью». → Исключить.
> 6. **Противоречивая разметка** (73 пары) и неразмеченные лица (22,5% кадров Train). → Исключить
>    противоречия; работать только с размеченными лицами.
> 7. **Профилей почти нет**, а их пропуски не случайны. → На профилях ответ «недостаточно данных».

### Что подтвердилось из предварительных замеров (раздел 6 плана)

| Факт из плана | Итог |
| --- | --- |
| Train 150 866 лиц (56% real), Val 15 345 (31%), Test-Dev 49 718 (42%) | подтвердилось |
| 74% кадров Train смешанные | подтвердилось |
| Медиана стороны лица Train 73 / 85 px, Val 191 / 192, Test-Dev 128 / 156 | подтвердилось |
| AUC размера лица Train 0,573, Val 0,512 | подтвердилось (интервал Train [0,570; 0,577]) |
| Внутри смешанных кадров fake меньше real (0,87) | число подтвердилось, **но объяснение другое**: это артефакт рамки fake |
| Загрязнение кропа ×1,3: Train real 3,8%, Val real 21% | подтвердилось |
| Анфас 60–72%, полупрофиль 24–38%, профиль 1–2% | почти: анфас 60–75%, полупрофиль 23–36%, профиль 0,6–1,4% |
| Нет совпадений геометрии кадров между сплитами | подтвердилось и по пикселям |

**Что оказалось неверным:** предварительный ITA (`src/measure.py`) считался с ошибкой (значения за ±90°)
по всей маске с глазами и волосами; его использовать нельзя, правильный ITA в `results/attributes.parquet`.

**Что нового:** структура «одно фото → две копии» (45 281 исходное фото); утечка личностей через серии
снимков; рамка fake туже рамки real; противоречивые и неполные метки; Val почти целиком из кадров с
двумя лицами; число лиц на кадре как самый сильный шорткат из разметки; шум и высокие частоты как
главный текстурный сигнал.

### Что берём в часть 2

- Таблица атрибутов `results/attributes.parquet` (215 929 лиц, флаги `ann_conflict`, `ann_double`,
  `neighbor_opposite_1.3`, `leak_any`, `yunet_found`, группы `source_id`, `scene_id`, `face_src_id`).
- **Шорткат-тест** (шаг 8) с групповой кросс-валидацией по `source_id`; признаки: число лиц на кадре,
  размер, позиция, поза, свет; отдельно для кропов по разметке и по детектору.
- **Парный анализ** (шаг 9) на 16,7 тыс. парах «оригинал → подделка», все атрибуты по одному окну.
- **Частоты и JPEG** (шаг 10): шум и высокие частоты, гипотеза о разной истории сжатия областей.
- **Эмбеддинги** (шаг 11): поиск того же человека в разных сплитах в другой позе.
- **Сдвиг сплитов** (шаг 12): размер лица и число лиц на кадре между Train, Val и Test-Dev.
""")
