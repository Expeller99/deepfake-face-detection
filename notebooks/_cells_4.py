# Ячейки ноутбука EDA: шаг 4 (визуальный осмотр).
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

**Что из этого следует.** Одного осмотра мало, нужны измерения (шаг 5) и модель. А сравнивать случайные real и
fake неудобно: это разные люди при разном свете. Поэтому дальше смотрим на одно и то же лицо.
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

**Что из этого следует.** След подделки нужно искать внутри маски и на её границе, а не в фоне. И раз вся
разница внутри пары создана подменой, на парах можно измерить, что именно она меняет (7.5), и проверить, видит
ли это модель (15.3).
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
текстура внутри. Это гипотеза по нескольким лицам. Проверяем её числами на парах в 7.5: там видно, что текстура
действительно меняется, но в среднем в другую сторону, мелкой ряби и зерна у подделки больше.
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
размытые лица это мелкие лица, растянутые до кропа, и смаз. Во всех этих «хвостах» есть и real, и fake.

**Что из этого следует.** Можно ожидать, что на таких лицах модель будет ошибаться чаще, в части 2 это проверяем
(раздел 14). Чтобы разложить лица по размеру, позе и свету, нужно сначала измерить их у каждого лица (шаг 5).
""")

