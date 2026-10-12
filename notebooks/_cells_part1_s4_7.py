# Ячейки ноутбука EDA_part1: шаги 4-7 и итог части 1.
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
# Шаг 4. Визуальный осмотр: «пощупать» датасет

**Что делаем.** Смотрим глазами: полные кадры с разметкой, кропы real и fake, пары из одного кадра,
одно и то же лицо до и после подмены, границу вклейки крупно, крайние случаи.

**Зачем.** Числа не показывают, *как выглядит* подделка. Не посмотрев на данные, нельзя понять, что
измеряют метрики шагов 5–7. Для осмотра используем чек-лист видимых артефактов из Celeb-DF
(Li et al., 2020): низкое разрешение лица, видимая граница вклейки, несовпадение цвета или тона кожи,
остатки исходного лица (второй контур бровей, подбородка), несогласованная ориентация лица и головы.

**Почему здесь.** Шаги 1–3 сказали, *что* лежит в данных и что считать объектом. Теперь смотрим на
объекты, чтобы сформулировать гипотезы, которые таблица атрибутов (шаг 5) превратит в числа.

**Правило.** Под каждой сеткой 2–3 предложения «что видно» без выводов, которые не подтвердят шаги 6–7.
Это **гипотезы**, а не выводы: визуальный осмотр субъективен.
""")

code(r"""
# Подготовка: быстрый доступ к пути кадра и функция кропа по строке таблицы faces
path_of = dict(zip(zip(frames["split"], frames["image_id"]), frames["path"]))
_img_cache = {}
def frame_img(split, image_id):
    # небольшой кэш, чтобы не читать один кадр много раз подряд
    key = (split, image_id)
    if key not in _img_cache:
        if len(_img_cache) > 64:
            _img_cache.clear()
        _img_cache[key] = read_rgb(path_of[key])
    return _img_cache[key]

def crop_of(r, scale=1.3, out=160, annotated=False):
    img = frame_img(r["split"], r["image_id"])
    if annotated:
        img = draw_faces(img, faces_by_frame[(r["split"], r["image_id"])], masks=False, letters=False)
    return crop_face(img, r["x"], r["y"], r["w"], r["h"], scale=scale, out=out)
""")

md(r"""
## 4.1 Двенадцать случайных кадров с рамками и масками
""")

code(r"""
pick = frames[frames["split"] == SPLITS[0]].sample(12, random_state=SEED)
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for ax, (_, fr) in zip(axes.ravel(), pick.iterrows()):
    g = faces_by_frame[(fr["split"], fr["image_id"])]
    ax.imshow(draw_faces(frame_img(fr["split"], fr["image_id"]), g))
    ax.set_title(f"{fr['split']} #{fr['image_id']} | {fr['frame_type']} | {(g['label'] == 'real').sum()}R {(g['label'] == 'fake').sum()}F", fontsize=9)
    ax.axis("off")
fig.suptitle(f"12 случайных кадров {SPLITS[0]} (seed = 42): маска закрашена, рамка R зелёная, F красная", fontsize=12)
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** _TODO_STEP4_1_
""")

md(r"""
## 4.2 Кропы real и fake рядом и мини-тест «угадай глазами»

**Что делаем.** Показываем 24 случайных кропа real и 24 кропа fake (×1,3 → 160 px), только лица
≥ 64 px, чтобы было что разглядывать. Ниже перемешанная сетка из 24 кропов без подписей: попробуйте
угадать сами, ответы в следующей ячейке. В статье OpenForensics люди угадывали **59,7%**
(в FF++ на сжатых видео 58,7–68,7%), то есть немного лучше монетки.
""")

code(r"""
big = faces[(faces["split"] == SPLITS[0]) & (faces["face_side_px"] >= 64)]
fig, axes = plt.subplots(6, 8, figsize=(16, 12.5))
for col0, lab in [(0, "real"), (4, "fake")]:
    smp = big[big["label"] == lab].sample(24, random_state=SEED)
    for k, (_, r) in enumerate(smp.iterrows()):
        ax = axes[k // 4, col0 + k % 4]
        ax.imshow(crop_of(r)); ax.axis("off")
        ax.set_title(f"{lab.upper()} {r['face_side_px']:.0f}px", fontsize=8, color=PLOT_COLOR[lab], fontweight="bold")
fig.suptitle("Слева 24 real, справа 24 fake (кроп x1,3, лица >= 64 px)", fontsize=12)
plt.tight_layout(); plt.show()
""")

code(r"""
# Мини-тест: 24 перемешанных кропа без подписей
quiz = pd.concat([big[big["label"] == "real"].sample(12, random_state=SEED + 1),
                  big[big["label"] == "fake"].sample(12, random_state=SEED + 1)]).sample(frac=1, random_state=SEED)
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
**Что видно.** _TODO_STEP4_2_
""")

md(r"""
## 4.3 Пары real и fake из одного кадра

**Что делаем.** Из смешанных кадров берём по одному real и одному fake лицу. У них общие свет, камера,
сжатие и фон, поэтому различие между ними ближе всего к «чистому» следу подделки (подробно: шаг 9).
""")

code(r"""
mixed_frames = faces[(faces["frame_type"] == "mixed") & (faces["split"] == SPLITS[0]) & (faces["face_side_px"] >= 64)]
ok_frames = mixed_frames.groupby(["split", "image_id"])["label"].nunique()
ok_frames = ok_frames[ok_frames == 2].sample(8, random_state=SEED).index
fig, axes = plt.subplots(2, 8, figsize=(17, 4.9))
for k, key in enumerate(ok_frames):
    g = mixed_frames[(mixed_frames["split"] == key[0]) & (mixed_frames["image_id"] == key[1])]
    for row, lab in enumerate(["real", "fake"]):
        r = g[g["label"] == lab].iloc[0]
        axes[row, k].imshow(crop_of(r)); axes[row, k].axis("off")
        axes[row, k].set_title(f"{lab.upper()} #{key[1]}", fontsize=8, color=PLOT_COLOR[lab], fontweight="bold")
fig.suptitle("Пары из одного кадра: сверху real, снизу fake (свет, камера и сжатие общие)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 4.4 Одно и то же лицо до и после подмены

**Что делаем.** В шаге 2 мы нашли копии одного исходного фото, где одно и то же лицо в одной копии
осталось настоящим, а в другой заменено. Это редкая для дипфейк-датасетов вещь: пара «оригинал → фейк»
с идентичным фоном (в Celeb-DF такие пары используют для метрики Mask-SSIM). Показываем оригинал, фейк
и карту разницы |real − fake|: она показывает, **какие пиксели на самом деле изменил генератор**.
""")

code(r"""
fs_mixed = faces.groupby("face_src_id")["label"].agg(lambda s: set(s))
fs_mixed = fs_mixed[fs_mixed.apply(lambda v: v == {"real", "fake"})].index
cand_src = faces[faces["face_src_id"].isin(fs_mixed) & (faces["face_side_px"] >= 96)]["face_src_id"].drop_duplicates()
pick = cand_src.sample(min(6, len(cand_src)), random_state=SEED)
fig, axes = plt.subplots(len(pick), 4, figsize=(13, 3.3 * len(pick)))
axes = np.atleast_2d(axes)
for row_axes, src in zip(axes, pick):
    g = faces[faces["face_src_id"] == src]
    r_real, r_fake = g[g["label"] == "real"].iloc[0], g[g["label"] == "fake"].iloc[0]
    # Оба кропа режем по ОДНОЙ рамке (рамке real-лица): рамки одного лица в двух копиях чуть
    # различаются, и без этого карта разницы показала бы сдвиг кропа, а не подмену
    box = (r_real["x"], r_real["y"], r_real["w"], r_real["h"])
    a = crop_face(frame_img(r_real["split"], r_real["image_id"]), *box, scale=1.6, out=224)
    b = crop_face(frame_img(r_fake["split"], r_fake["image_id"]), *box, scale=1.6, out=224)
    diff = np.abs(a.astype(int) - b.astype(int)).sum(axis=2)
    seg_vis = crop_face(draw_faces(frame_img(r_fake["split"], r_fake["image_id"]), g[g.index == r_fake.name], masks=True, letters=False),
                        *box, scale=1.6, out=224)
    for ax, im, t in zip(row_axes, [a, b, diff, seg_vis], ["REAL (оригинал)", "FAKE (подмена)", "|real - fake|", "маска fake из разметки"]):
        ax.imshow(im, cmap="magma" if im.ndim == 2 else None, vmin=0, vmax=120 if im.ndim == 2 else None)
        ax.set_title(t, fontsize=9); ax.axis("off")
fig.suptitle("Одно исходное лицо: настоящее и подменённое (кроп x1,6 по одной рамке) и карта разницы", y=1.0)
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** _TODO_STEP4_4_
""")

md(r"""
## 4.5 Граница вклейки крупно и высокие частоты

**Что делаем.** (1) Рисуем контур маски на fake-кропе и увеличиваем участок границы в 4 раза.
(2) Считаем «высокочастотный остаток» = кроп минус его размытая копия (гауссово размытие σ = 2):
остаются только мелкие детали и шум. Если вклейка оставила шов или другую «текстуру», на остатке будет
видна граница между лицом и фоном.

> **Термин. Высокие частоты**: быстрые изменения яркости (края, текстура кожи, шум). Генератор и
> пуассоновское смешивание меняют их иначе, чем камера, поэтому подделку часто проще увидеть в остатке,
> чем на самой картинке.
""")

code(r"""
def highpass(img, sigma=2.0):
    # остаток = картинка минус её размытая копия (в оттенках серого), усиленный для показа
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)

rows = []
for lab in ["real", "fake"]:
    rows += [r for _, r in faces[(faces["label"] == lab) & (faces["face_side_px"] >= 160) & (faces["split"] == SPLITS[0])].sample(3, random_state=SEED + 2).iterrows()]
fig, axes = plt.subplots(len(rows), 4, figsize=(13, 3.2 * len(rows)))
for row_axes, r in zip(axes, rows):
    img = frame_img(r["split"], r["image_id"])
    H, W = img.shape[:2]
    m = polygon_mask(r["segmentation"], H, W)
    contour = img.copy()
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(contour, cnts, -1, (255, 255, 0), max(1, int(r["face_side_px"] / 120)))
    crop = crop_face(img, r["x"], r["y"], r["w"], r["h"], 1.3, 256)
    crop_c = crop_face(contour, r["x"], r["y"], r["w"], r["h"], 1.3, 256)
    hp = highpass(crop)
    # увеличенный участок 64x64 вокруг левой границы маски на уровне середины кропа
    mcrop = crop_face(m * 255, r["x"], r["y"], r["w"], r["h"], 1.3, 256)
    inside = np.where(mcrop[128] > 127)[0]
    bx = int(inside[0]) if len(inside) else 48
    bx = min(max(bx, 32), 256 - 32)
    zoom = crop[96:160, bx - 32:bx + 32]
    for ax, im, t in zip(row_axes, [crop_c, cv2.resize(zoom, (256, 256), interpolation=cv2.INTER_NEAREST), hp, None],
                         ["кроп + контур маски", "левая граница маски x4", "высокочастотный остаток", ""]):
        if im is None:
            ax.hist(hp.ravel(), bins=60, range=(-30, 30), color=PLOT_COLOR[r["label"]])
            ax.set_title("гистограмма остатка", fontsize=9); ax.set_yticks([])
            continue
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=-20 if im.ndim == 2 else None, vmax=20 if im.ndim == 2 else None)
        ax.set_title(t, fontsize=9); ax.axis("off")
    row_axes[0].set_ylabel(r["label"].upper())
    row_axes[0].text(-10, 128, r["label"].upper(), rotation=90, va="center", ha="right", fontsize=11,
                     color=PLOT_COLOR[r["label"]], fontweight="bold")
fig.suptitle("Верхние 3 ряда real, нижние 3 ряда fake: контур маски, увеличенная граница, высокочастотный остаток")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** _TODO_STEP4_5_
""")

md(r"""
## 4.6 Крайние случаи: маленькие, тёмные, светлые, профили, размытые

**Что делаем.** Показываем «углы» распределений, на которых модель будет ошибаться чаще всего.
Здесь мы на шаг забегаем вперёд: яркость, поза и резкость измерены скриптом шага 5
(`src/of_attributes.py`), а в шаге 4 используем их только для **выбора** примеров. Сами величины
объясняются в шаге 5.
""")

code(r"""
# Загружаем сырые атрибуты, посчитанные в фоне (если их нет, шаг 5 их посчитает)
for s in SPLITS:
    if not (CACHE / f"attr_raw_{s}.parquet").exists():
        subprocess.run([sys.executable, str(ROOT / "src" / "of_attributes.py"), s], check=True)
attr_raw = pd.concat([pd.read_parquet(CACHE / f"attr_raw_{s}.parquet") for s in SPLITS], ignore_index=True)
tmp = faces.merge(attr_raw, on=["split", "face_id"], how="left")
tmp["abs_yaw"] = tmp["yaw"].abs()

groups = [
    ("самые маленькие (< 24 px)", tmp[tmp["face_side_px"] < 24].sample(5, random_state=SEED)),
    ("самые тёмные (L* лица)", tmp[tmp["face_side_px"] >= 48].nsmallest(200, "face_L_mean").sample(5, random_state=SEED)),
    ("самые светлые (L* лица)", tmp[tmp["face_side_px"] >= 48].nlargest(200, "face_L_mean").sample(5, random_state=SEED)),
    ("профиль по MediaPipe (|yaw| > 40°)", tmp[(tmp["abs_yaw"] > 40) & (tmp["face_side_px"] >= 48)].sample(5, random_state=SEED)),
    ("MediaPipe не нашёл лицо", tmp[(~tmp["pose_ok"].astype(bool)) & (tmp["face_side_px"] >= 48)].sample(5, random_state=SEED)),
    ("самые размытые (резкость)", tmp[tmp["face_side_px"] >= 48].nsmallest(200, "sharp_lap").sample(5, random_state=SEED)),
]
fig, axes = plt.subplots(len(groups), 5, figsize=(12, 2.75 * len(groups)))
for row_axes, (name, sel) in zip(axes, groups):
    for ax, (_, r) in zip(row_axes, sel.iterrows()):
        ax.imshow(crop_of(r, out=128)); ax.axis("off")
        ax.set_title(f"{r['label'].upper()} {r['face_side_px']:.0f}px", fontsize=8, color=PLOT_COLOR[r["label"]], fontweight="bold")
    row_axes[0].text(-8, 64, name, rotation=90, ha="right", va="center", fontsize=9)
fig.suptitle("Крайние случаи (каждый ряд = 5 случайных из «хвоста»)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видно.** _TODO_STEP4_6_

### Итог шага 4 (гипотезы для шагов 5–7)

_TODO_STEP4_SUMMARY_
""")

# =====================================================================
# ШАГ 5. ТАБЛИЦА АТРИБУТОВ
# =====================================================================
md(r"""
---
# Шаг 5. Таблица атрибутов: картинки → таблица «строка = лицо»

**Что делаем.** Превращаем каждое лицо в строку таблицы с измеримыми свойствами: геометрия, файл,
поза, освещение, качество, тон кожи, доля высоких частот.

**Зачем.** Стандартные инструменты EDA (describe, пропуски, выбросы, корреляции, pairplot) работают с
таблицами. Чтобы применить их к картинкам, нужно описать каждую картинку числами. Подход повторяет
массовую разметку атрибутов в Xu et al. (2022) и AI-Face (2025), но вместо демографии мы меряем
**условия съёмки**, потому что именно они могут стать шорткатами.

**Важно: это инструмент диагностики, а не вход модели.** Модель будет смотреть на пиксели. Таблица
нужна, чтобы увидеть, чем различаются классы *помимо* подделки.

**Почему здесь.** После осмотра (шаг 4) у нас есть гипотезы («фейки крупнее», «профили редки»,
«тёмных лиц мало»). Проверить их можно только числами.
""")

md(r"""
## 5.1 Инструменты измерения: как устроены и где ошибаются

| Атрибуты | Инструмент | Как работает | Слабые места |
| --- | --- | --- | --- |
| `yaw`, `pitch`, `roll`, `pose_ok` | **MediaPipe Face Landmarker** (Google) | детектор BlazeFace находит лицо, вторая сеть ставит **478 точек** 3D-сетки лица; по сетке оценивается матрица поворота головы, из неё углы Эйлера | обучен в основном на фронтальных лицах; на профилях > 45–60° и лицах < 40 px либо не находит лицо, либо занижает угол (Lutz & Bassett, 2021: ошибка оценщика позы сама может коррелировать с классом) |
| `yn_yaw_proxy`, `yn_ok` | **YuNet** (OpenCV) | 5 точек: глаза, нос, уголки рта. Прокси поворота = (x носа − x середины глаз) / расстояние между глазами | это не угол, а грубая шкала; нужна как **независимый** второй прибор: проверить MediaPipe и посмотреть на лица, где он отказал |
| `face_L_mean`, `face_L_std`, `bg_L_mean`, `lr_asym`, `overexp`, `underexp` | **CIE Lab** по полигон-маске из разметки | L\* = светлота 0…100, близкая к восприятию человека; считаем по пикселям маски лица (а не по ландмаркам), поэтому пропусков нет | маска fake = область подмены, маска real = разметка лица; формы могут чуть различаться (шаг 3.3) |
| `ita` | **ITA** по участкам щёк (точки 50 и 280 сетки MediaPipe) | ITA = arctan((L\* − 50) / b\*) · 180/π: чем больше, тем светлее кожа | зависит от освещения и баланса белого; это светлота **снимка**, а не демография (Howard et al., 2021); пропуск там же, где нет ландмарков |
| `sharp_lap` | дисперсия **лапласиана** на кропе рамки 128×128 | лапласиан выделяет резкие перепады; большая дисперсия = много резких краёв | сильно зависит от размера лица (маленькое лицо при увеличении размывается) и от шума |
| `noise_est` | оценка шума **Иммеркера** (1996) | свёртка с ядром, которое гасит плавные перепады; средний модуль отклика ∝ σ шума | путает мелкую текстуру с шумом |
| `hf_ratio` | **БПФ** (быстрое преобразование Фурье) кропа 128×128 | доля мощности спектра в верхней трети частот | смешивает резкость, шум, сжатие и след генератора; подробно в шаге 10 |
| `jpeg_q` | таблицы квантования JPEG | см. шаг 2.3 | у всех кадров 100, столбец константный |

> **Термин. Углы Эйлера yaw / pitch / roll**: три угла поворота головы: yaw «нет-нет» (влево-вправо),
> pitch «да-да» (вверх-вниз), roll наклон к плечу. Диапазон −90°…+90°.
> **Бины позы по |yaw|:** < 15° анфас, 15–45° полупрофиль, > 45° профиль (как в плане).
""")

code(r"""
# Сборка таблицы атрибутов: геометрия из разметки + файл кадра + пиксельные атрибуты из кэша
df = faces.drop(columns=["segmentation"], errors="ignore").merge(attr_raw, on=["split", "face_id"], how="left", validate="one_to_one")
df = df.merge(frames[["split", "image_id", "bytes", "jpeg_q", "exif_orient"]], on=["split", "image_id"], how="left")
df = df.rename(columns={"width": "img_w", "height": "img_h"})

# Геометрия лица в кадре
df["bbox_frac"] = df["w"] * df["h"] / (df["img_w"] * df["img_h"])   # доля площади кадра, 0..1
df["cx"] = (df["x"] + df["w"] / 2) / df["img_w"]                     # центр лица, 0 = левый край, 1 = правый
df["cy"] = (df["y"] + df["h"] / 2) / df["img_h"]                     # 0 = верх, 1 = низ
df["touches_border"] = (df["x"] <= 1) | (df["y"] <= 1) | (df["x"] + df["w"] >= df["img_w"] - 1) | (df["y"] + df["h"] >= df["img_h"] - 1)

# Поза: модуль и бины. pose_ok = False -> поза не измерена (пропуск, не ноль!)
df["pose_ok"] = df["pose_ok"].fillna(False).astype(bool)   # NaN (кадр не прочитан) считаем «не измерено»
df["abs_yaw"] = df["yaw"].abs()
df["pose_bin"] = pd.cut(df["abs_yaw"], [0, 15, 45, 90.01], labels=["анфас <15°", "полупрофиль 15-45°", "профиль >45°"], right=False)
df["pose_bin"] = df["pose_bin"].cat.add_categories("не измерено").fillna("не измерено")

df["y_fake"] = (df["label"] == "fake").astype(int)   # метка числом: 1 = fake
print(f"Таблица атрибутов: {df.shape[0]:,} строк x {df.shape[1]} столбцов")
""")

md(r"""
## 5.2 Словарь столбцов

Классификация столбцов по типам (как в стандартном профилировании данных): **идентификатор** (ключи),
**измерение** (категория для группировки), **метрика** (число), **флаг** (да/нет).
""")

code(r"""
dictionary = [
    ("split, face_id", "идентификатор", "ключ лица (уникален в паре)", "JSON"),
    ("image_id", "идентификатор", "кадр внутри сплита", "JSON"),
    ("source_id / scene_id / face_src_id", "идентификатор", "группа копий одного фото / одной сцены / одного исходного лица", "шаг 2"),
    ("label, y_fake", "измерение", "метка real/fake (y_fake: 1 = fake)", "JSON"),
    ("frame_type, n_faces_in_frame", "измерение", "all_real / all_fake / mixed; лиц на кадре", "шаг 3"),
    ("size_bin, pose_bin", "измерение", "бины размера лица и позы", "шаги 3, 5"),
    ("img_w, img_h, bytes, jpeg_q, exif_orient", "метрика", "размер кадра px, байты файла, качество JPEG 1..100, EXIF", "файл"),
    ("x, y, w, h", "метрика", "рамка лица, px", "JSON"),
    ("face_side_px", "метрика", "sqrt(w*h), px; < 32 почти не различимо", "JSON"),
    ("bbox_frac", "метрика", "площадь рамки / площадь кадра, 0..1", "JSON"),
    ("cx, cy", "метрика", "центр лица в долях кадра, 0..1", "JSON"),
    ("mask_frac_of_bbox", "метрика", "площадь полигона / площадь рамки, 0..~1", "JSON"),
    ("touches_border, bbox_outside", "флаг", "рамка касается края / выходит за кадр", "JSON"),
    ("neighbor_any_1.3, neighbor_opposite_1.3 (и 2.0)", "флаг", ">= 20% рамки соседа (любого / с другой меткой) в кропе", "шаг 3"),
    ("yunet_found, yunet_iou", "флаг / метрика", "нашёл ли лицо независимый детектор YuNet", "шаг 3"),
    ("pose_ok, pose_fail, mp_n_faces", "флаг", "MediaPipe нашёл лицо в центре кропа; причина отказа", "MediaPipe"),
    ("yaw, pitch, roll, abs_yaw", "метрика", "углы головы, градусы, -90..+90", "MediaPipe"),
    ("yn_ok, yn_score, yn_yaw_proxy", "флаг / метрика", "детекция YuNet в кропе; прокси поворота (0 = анфас)", "YuNet"),
    ("face_L_mean, face_L_std", "метрика", "средняя светлота L* лица 0..100 и её разброс", "Lab по маске"),
    ("bg_L_mean", "метрика", "светлота фона вокруг лица (квадрат x2,0 минус маска)", "Lab"),
    ("lr_asym", "метрика", "L* левой половины минус правой, -100..100; |.| > 10 боковой свет", "Lab по маске"),
    ("overexp, underexp", "метрика", "доля пикселей лица >= 250 / <= 5 по яркости, 0..1", "маска"),
    ("ita", "метрика", "ITA щёк, градусы: > 55 очень светлая ... < -30 тёмная", "Lab + ландмарки"),
    ("sharp_lap", "метрика", "дисперсия лапласиана кропа 128 px, >= 0", "OpenCV"),
    ("noise_est", "метрика", "оценка σ шума, уровни яркости", "OpenCV"),
    ("hf_ratio", "метрика", "доля энергии спектра в верхней трети частот, 0..1", "FFT"),
]
pd.DataFrame(dictionary, columns=["столбец", "тип", "смысл и единицы", "источник"])
""")

code(r"""
display(df.head(3).T.head(60))
df.info(verbose=True, show_counts=True)
""")

md(r"""
## 5.3 Проверка самих инструментов (валидность измерений)

Прежде чем верить атрибутам, проверяем приборы. **Валидность** (измеряет ли прибор то, что заявлено)
проверяем двумя способами:
1. **Согласие двух независимых приборов**: yaw MediaPipe против прокси YuNet. Если оба меряют поворот,
   они должны быть сильно связаны. Меру связи берём **ρ Спирмена** (корреляция рангов: −1…+1, 0 = нет
   монотонной связи), потому что прокси YuNet нелинейно связан с углом.
2. **Глазами**: лица, упорядоченные по yaw. Знак и величина угла должны соответствовать картинке.
""")

code(r"""
from scipy.stats import spearmanr
ok = df[df["pose_ok"] & df["yn_ok"].astype(bool)]
rho, _ = spearmanr(ok["yaw"], ok["yn_yaw_proxy"])
rho_abs, _ = spearmanr(ok["abs_yaw"], ok["yn_yaw_proxy"].abs())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sub = ok.sample(min(len(ok), 20000), random_state=SEED)
axes[0].hexbin(sub["yaw"], sub["yn_yaw_proxy"].clip(-1.5, 1.5), gridsize=60, bins="log", cmap="Blues")
axes[0].set_xlabel("yaw MediaPipe, градусы"); axes[0].set_ylabel("прокси поворота YuNet")
axes[0].set_title(f"Два прибора согласны: ρ Спирмена = {rho:.2f} (для |yaw|: {rho_abs:.2f})")
q = ok.groupby(pd.cut(ok["yaw"], np.arange(-60, 61, 5)), observed=True)["yn_yaw_proxy"].median()
axes[1].plot([i.mid for i in q.index], q.values, marker="o")
axes[1].set_xlabel("yaw MediaPipe (бины по 5°)"); axes[1].set_ylabel("медиана прокси YuNet")
axes[1].set_title("Зависимость монотонная: оба прибора видят один и тот же поворот")
plt.tight_layout(); plt.show()
""")

code(r"""
# Глазами: по 2 лица в каждом бине yaw от -60 до +60 (шаг 15 градусов)
bins_yaw = [-60, -45, -30, -15, -5, 5, 15, 30, 45, 60]
fig, axes = plt.subplots(2, len(bins_yaw) - 1, figsize=(17, 4.6))
for k in range(len(bins_yaw) - 1):
    sel = df[df["pose_ok"] & df["yaw"].between(bins_yaw[k], bins_yaw[k + 1]) & (df["face_side_px"] >= 80)]
    for row in range(2):
        ax = axes[row, k]; ax.axis("off")
        if len(sel) > row:
            r = sel.sample(2, random_state=SEED).iloc[row]
            ax.imshow(crop_of(r, out=128))
            ax.set_title(f"yaw {r['yaw']:.0f}°", fontsize=8)
fig.suptitle("Лица по возрастанию yaw: при yaw < 0 голова повёрнута в одну сторону, при yaw > 0 в другую")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** _TODO_STEP5_3_
""")

code(r"""
# Сохраняем таблицу атрибутов для части 2
attr_cols = [c for c in df.columns if c not in ("segmentation", "category_id", "iscrowd", "file_name", "path")]
RESULTS.mkdir(exist_ok=True)
df[attr_cols].to_parquet(RESULTS / "attributes.parquet", index=False)
print("Сохранено:", RESULTS / "attributes.parquet", "|", len(df), "строк,", len(attr_cols), "столбцов")
""")

# =====================================================================
# ШАГ 6. ОДНОМЕРНЫЙ АНАЛИЗ
# =====================================================================
md(r"""
---
# Шаг 6. Одномерный анализ: describe, пропуски, ошибочные значения, выбросы

**Что делаем.** Изучаем каждый атрибут по отдельности: масштаб, форму распределения, пропуски,
невозможные значения, выбросы.

**Зачем.** На шаге 8 (часть 2) мы будем связывать атрибуты с меткой. Если не знать, где у признака
хвосты и дыры, корреляции и AUC будут искажены выбросами и неслучайными пропусками.

**Почему здесь.** Таблица собрана (шаг 5), но ещё не «понята». Это последний шаг перед сравнением
классов в шаге 7.
""")

md(r"""
## 6.1 describe: общая сводка и сводка по сплитам и классам

Для скошенных величин (размеры, резкость) медиана и квартили говорят больше, чем среднее и σ.
Поэтому показываем перцентили p1, p5, p25, p50, p75, p95, p99.
""")

code(r"""
num_cols = ["face_side_px", "bbox_frac", "mask_frac_of_bbox", "cx", "cy", "n_faces_in_frame", "yaw", "pitch", "roll",
            "yn_yaw_proxy", "face_L_mean", "face_L_std", "bg_L_mean", "lr_asym", "overexp", "underexp", "ita",
            "sharp_lap", "noise_est", "hf_ratio", "img_w", "img_h", "bytes", "jpeg_q"]
desc = df[num_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
desc["пропуски"] = df[num_cols].isna().mean()
desc["skew"] = df[num_cols].skew()
display(desc.style.format(precision=3).format({"count": "{:,.0f}", "пропуски": "{:.1%}"}))
display(df[["split", "label", "frame_type", "size_bin", "pose_bin", "pose_fail"]].astype("string").describe())
""")

code(r"""
# Медианы и межквартильный размах (IQR = p75 - p25) по сплитам и классам для ключевых атрибутов
key = ["face_side_px", "bbox_frac", "abs_yaw", "face_L_mean", "lr_asym", "sharp_lap", "ita", "hf_ratio"]
med = df.groupby(["split", "label"])[key].median().loc[SPLITS]
iqr = (df.groupby(["split", "label"])[key].quantile(0.75) - df.groupby(["split", "label"])[key].quantile(0.25)).loc[SPLITS]
display(Markdown("**Медианы**")); display(med.style.format(precision=3))
display(Markdown("**IQR (разброс средней половины данных)**")); display(iqr.style.format(precision=3))
""")

md(r"""
**Полнота столбцов.** Оценка из стандартного профилирования данных: > 99% заполнено: полный;
95–99%: почти полный (разобраться с пропусками); 80–95%: неполный; < 80%: разреженный.
""")

code(r"""
fill = df.notna().mean().sort_values()
grade = pd.cut(fill, [0, 0.8, 0.95, 0.99, 1.0001], labels=["разреженный <80%", "неполный 80-95%", "почти полный 95-99%", "полный >99%"], right=False)
completeness = pd.DataFrame({"заполнено": fill, "оценка": grade})
completeness[completeness["заполнено"] < 1].style.format({"заполнено": "{:.2%}"})
""")

md(r"""
**Что видим.** _TODO_STEP6_1_
""")

code(r"""
# Гистограммы ключевых атрибутов по классам (Train): лог-шкала там, где распределение скошено
plot_cols = [("face_side_px", True), ("bbox_frac", True), ("abs_yaw", False), ("pitch", False),
             ("face_L_mean", False), ("lr_asym", False), ("sharp_lap", True), ("ita", False),
             ("noise_est", True), ("hf_ratio", True), ("mask_frac_of_bbox", False), ("n_faces_in_frame", False)]
d0 = df[df["split"] == SPLITS[0]]
fig, axes = plt.subplots(3, 4, figsize=(17, 10))
for ax, (c, logx) in zip(axes.ravel(), plot_cols):
    v = d0[c].dropna()
    v = v[v > 0] if logx else v
    lo, hi = v.quantile(0.005), v.quantile(0.995)
    bins = np.logspace(np.log10(lo), np.log10(hi), 50) if logx else np.linspace(lo, hi, 50)
    for lab in ["real", "fake"]:
        x = d0.loc[d0["label"] == lab, c].dropna()
        ax.hist(x, bins=bins, density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: медиана {x.median():.3g}")
    if logx:
        ax.set_xscale("log")
    ax.set_title(c); ax.legend(fontsize=7)
fig.suptitle(f"Распределения атрибутов в {SPLITS[0]} по классам (лог-шкала у скошенных)", fontsize=12)
plt.tight_layout(); plt.show()
""")

code(r"""
# Boxplot: те же атрибуты по сплитам и классам (усы = 1,5 IQR, точки-выбросы не рисуем, их смотрим в 6.4)
box_cols = ["face_side_px", "abs_yaw", "face_L_mean", "sharp_lap", "ita", "hf_ratio"]
fig, axes = plt.subplots(1, len(box_cols), figsize=(18, 4))
for ax, c in zip(axes, box_cols):
    data, pos, cols = [], [], []
    for i, s in enumerate(SPLITS):
        for j, lab in enumerate(["real", "fake"]):
            data.append(df.loc[(df["split"] == s) & (df["label"] == lab), c].dropna())
            pos.append(i * 3 + j); cols.append(PLOT_COLOR[lab])
    bp = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    ax.set_xticks([i * 3 + 0.5 for i in range(len(SPLITS))], SPLITS, fontsize=8)
    if c in ("face_side_px", "sharp_lap", "hf_ratio"):
        ax.set_yscale("log")
    ax.set_title(c)
fig.suptitle("Boxplot по сплитам: левый ящик real, правый fake", fontsize=12)
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** _TODO_STEP6_1B_
""")

md(r"""
## 6.2 Пропуски и гипотеза MNAR

**Где появляются пропуски.** Поза (`yaw`, `pitch`, `roll`) и ITA пустые, когда MediaPipe не нашёл лицо
в центре кропа (`pose_ok = False`). Освещение считаем по маске из разметки, поэтому там пропусков почти нет.

> **Термин. Механизмы пропусков (Rubin, 1976).**
> **MCAR**: пропуск совершенно случаен (монетка). **MAR**: пропуск зависит от *других наблюдаемых*
> признаков (например, от размера лица, который мы знаем). **MNAR**: пропуск зависит от *самого
> пропущенного значения* (позы нет именно потому, что поза профильная).
> При MNAR простое удаление пропусков **смещает** выводы: из выборки исчезают как раз «трудные» лица.

**Гипотеза H6.1:** пропуски позы не случайны. Проверяем по трём линиям:
1. доля пропусков по бинам размера лица (MAR-часть: связь с наблюдаемым размером);
2. прокси поворота YuNet у лиц с пропуском и без (MNAR-часть: у пропусков прокси должен быть больше);
3. связь «пропуск ↔ метка» через **V Крамера** в целом и внутри бинов размера.

> **Термин. V Крамера** (0…1): сила связи двух категориальных признаков, построенная на статистике
> хи-квадрат: V = sqrt(χ² / (n · (min(r, c) − 1))). < 0,1 слабая связь, 0,1–0,3 умеренная, > 0,3 сильная.
> Используем её, потому что «пропуск» и «метка»: категории, а V не зависит от размера выборки
> (в отличие от p-value, которое при n ≈ 200 000 почти всегда < 0,001).
""")

code(r"""
from scipy.stats import chi2_contingency

def cramers_v(a, b):
    # V Крамера для двух категориальных рядов
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))

df["pose_missing"] = ~df["pose_ok"]
miss = pd.DataFrame({
    "доля пропусков позы": df.groupby(["split", "label"])["pose_missing"].mean(),
    "из них: нет лица": df.assign(z=df["pose_fail"] == "no_face").groupby(["split", "label"])["z"].mean(),
    "из них: лицо не в центре": df.assign(z=df["pose_fail"] == "off_center").groupby(["split", "label"])["z"].mean(),
}).loc[SPLITS]
display(miss.style.format("{:.2%}"))
by_size = df.groupby(["size_bin", "label"], observed=True)["pose_missing"].mean().unstack()
by_size["n лиц"] = df.groupby("size_bin", observed=True).size()
display(Markdown("**Доля пропусков позы по размеру лица (все сплиты)**")); display(by_size.style.format({"real": "{:.1%}", "fake": "{:.1%}", "n лиц": "{:,.0f}"}))
""")

code(r"""
# Линия 2 (MNAR): у лиц без позы MediaPipe прокси поворота по YuNet больше?
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (title, sub) in zip(axes, [("лица >= 64 px", df[df["face_side_px"] >= 64]), ("лица 32-64 px", df[df["face_side_px"].between(32, 64)])]):
    for miss_flag, col, name in [(False, "#2a78d6", "поза измерена"), (True, "#eb6834", "поза НЕ измерена")]:
        v = sub.loc[(sub["pose_missing"] == miss_flag) & sub["yn_ok"].astype(bool), "yn_yaw_proxy"].abs().clip(upper=1.5)
        ax.hist(v, bins=np.linspace(0, 1.5, 40), density=True, histtype="step", lw=2, color=col,
                label=f"{name}: n={len(v):,}, медиана {v.median():.2f}")
    ax.set_xlabel("|прокси поворота YuNet| (0 = анфас)"); ax.set_title(title); ax.legend(fontsize=8)
fig.suptitle("Там, где MediaPipe не дал позу, лица по независимому прибору повёрнуты сильнее: пропуск зависит от позы (MNAR)")
plt.tight_layout(); plt.show()

# Линия 3: связь пропуска с меткой в целом и внутри бинов размера
rows = [("все лица", cramers_v(df["pose_missing"], df["label"]))]
for b, g in df.groupby("size_bin", observed=True):
    rows.append((f"размер {b}", cramers_v(g["pose_missing"], g["label"])))
for s, g in df.groupby("split"):
    rows.append((f"сплит {s}", cramers_v(g["pose_missing"], g["label"])))
pd.DataFrame(rows, columns=["подвыборка", "V Крамера (пропуск позы ↔ метка)"]).style.format(precision=3)
""")

code(r"""
# Тепловая карта пропусков: доля пустых значений по столбцам в каждой группе сплит x метка
mcols = ["yaw", "pitch", "roll", "ita", "yn_yaw_proxy", "face_L_mean", "bg_L_mean", "lr_asym", "sharp_lap", "hf_ratio"]
heat = df.groupby(["split", "label"])[mcols].apply(lambda g: g.isna().mean()).loc[SPLITS]
fig, ax = plt.subplots(figsize=(11, 3.2))
im = ax.imshow(heat.values, cmap="Oranges", vmin=0, vmax=max(0.05, heat.values.max()))
ax.set_xticks(range(len(mcols)), mcols, rotation=30, ha="right"); ax.set_yticks(range(len(heat)), [f"{a} / {b}" for a, b in heat.index])
for (i, j), v in np.ndenumerate(heat.values):
    ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8)
plt.colorbar(im, ax=ax, label="доля пропусков"); ax.set_title("Пропуски сосредоточены в позе и ITA (одна причина: MediaPipe не нашёл лицо)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** _TODO_STEP6_2_
""")

md(r"""
## 6.3 Ошибочные (невозможные) значения

Аналог «отрицательного возраста» в табличных данных. Для каждого правила считаем число нарушений.
""")

code(r"""
rules = {
    "рамка выходит за кадр": df["bbox_outside"],
    "нулевая площадь рамки": (df["w"] <= 0) | (df["h"] <= 0),
    "маска больше рамки более чем на 10%": df["mask_frac_of_bbox"] > 1.1,
    "|yaw| > 90°": df["abs_yaw"] > 90,
    "|pitch| > 90° или |roll| > 90°": (df["pitch"].abs() > 90) | (df["roll"].abs() > 90),
    "L* вне 0..100": (df["face_L_mean"] < 0) | (df["face_L_mean"] > 100),
    "ITA вне -90..90": df["ita"].abs() > 90,
    "метка не 0/1": ~df["y_fake"].isin([0, 1]),
    "лицо полностью чёрное или белое (std L* < 1)": df["face_L_std"] < 1,
    "одно лицо размечено дважды (одна метка)": df["ann_double"],
    "противоречие: real и fake на одном лице": df["ann_conflict"],
}
errs = pd.DataFrame({"нарушений": {k: int(v.sum()) for k, v in rules.items()},
                     "доля": {k: float(v.mean()) for k, v in rules.items()}})
errs.style.format({"нарушений": "{:,.0f}", "доля": "{:.4%}"})
""")

md(r"""
**Что видим.** _TODO_STEP6_3_
""")

md(r"""
## 6.4 Выбросы

**Правило IQR (Тьюки).** Выброс = значение за пределами [Q1 − 1,5·IQR, Q3 + 1,5·IQR], где Q1, Q3:
первый и третий квартили. Правило не предполагает нормальности, поэтому подходит для наших скошенных
величин. Для `face_side_px` и `sharp_lap` считаем в лог-шкале: иначе «выбросами» станет весь правый хвост.

**Решение по умолчанию.** Выброс в фотографиях обычно отражает реальные условия съёмки (очень тёмное фото,
крупный план). Удалять их нельзя, иначе модель не увидит трудные случаи. Удаляем только явный брак.
""")

code(r"""
def iqr_flags(x, log=False):
    v = np.log10(x.clip(lower=1e-9)) if log else x
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return (v < lo), (v > hi)

out_rows = []
for c, lg in [("face_side_px", True), ("sharp_lap", True), ("face_L_mean", False), ("lr_asym", False), ("ita", False), ("noise_est", True)]:
    for s in SPLITS:
        for lab in ["real", "fake"]:
            g = df[(df["split"] == s) & (df["label"] == lab)][c].dropna()
            lo, hi = iqr_flags(df[c].dropna(), lg)       # границы считаем по всей таблице
            out_rows.append({"атрибут": c, "сплит": s, "метка": lab,
                             "ниже": lo.reindex(g.index).mean(), "выше": hi.reindex(g.index).mean()})
outl = pd.DataFrame(out_rows).pivot_table(index=["атрибут", "сплит"], columns="метка", values=["ниже", "выше"])
outl.style.format("{:.1%}")
""")

code(r"""
# 16 выбросов глазами: по 4 из самых тёмных, самых светлых, самых резких и самых шумных лиц (>= 48 px)
big = df[df["face_side_px"] >= 48]
sel = [("тёмные (L*)", big.nsmallest(4, "face_L_mean")), ("светлые (L*)", big.nlargest(4, "face_L_mean")),
       ("сверхрезкие", big.nlargest(4, "sharp_lap")), ("шумные", big.nlargest(4, "noise_est"))]
fig, axes = plt.subplots(4, 4, figsize=(10, 11))
for row_axes, (name, g) in zip(axes, sel):
    for ax, (_, r) in zip(row_axes, g.iterrows()):
        ax.imshow(crop_of(r, out=128)); ax.axis("off")
        ax.set_title(f"{name}: {r['label']}", fontsize=8, color=PLOT_COLOR[r["label"]])
fig.suptitle("Выбросы по IQR: реальные условия съёмки или брак?")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** _TODO_STEP6_4_

### Итог шага 6

_TODO_STEP6_SUMMARY_
""")

# =====================================================================
# ШАГ 7. ВОПРОСЫ НАУЧНИКА
# =====================================================================
md(r"""
---
# Шаг 7. Вопросы научника: лицо и фон, угол, анфас, освещение

**Что делаем.** Отвечаем на четыре вопроса научного руководителя, каждый **в двух смыслах**:
- **(а) покрытие**: какие условия вообще есть в данных (на что модель сможет обобщаться);
- **(б) смещение**: различаются ли эти условия у real и fake (может ли модель на них «списать»).

**Почему здесь.** Атрибуты измерены и проверены (шаги 5–6), пропуски и выбросы поняты. Теперь можно
сравнивать классы, не боясь, что различие создано ошибкой измерения.

### Метрики смещения: как они связаны друг с другом

Нам нужна мера «насколько различаются распределения признака у real и fake». Выстроим её логически.

1. Возьмём случайное fake-лицо и случайное real-лицо. Пусть **A = P(значение у fake > значения у real)**
   (ничьи считаем пополам). Это и есть **ROC-AUC** признака как «детектора»: если бы мы предсказывали
   fake по одному этому признаку, AUC показал бы качество. 0,5: признак бесполезен, 1: классы
   разделяются идеально, < 0,5: связь обратная.
2. Направление связи нам не важно (модель выучит и обратную), поэтому берём **симметричный AUC =
   max(A, 1 − A)**, диапазон 0,5…1. Шкала команды: ≤ 0,55 пренебрежимо; 0,55–0,65 слабый;
   0,65–0,75 заметный; > 0,75 сильный шорткат.
3. **Cliff's δ = P(fake > real) − P(fake < real) = 2A − 1**, диапазон −1…+1. Это та же информация,
   но со знаком и в привычной шкале размера эффекта (Romano et al., 2006): |δ| < 0,147 пренебрежимо;
   < 0,33 малый; < 0,474 средний; ≥ 0,474 большой.
4. AUC и δ сравнивают «кто больше». Они не видят, если распределения различаются **формой** при равных
   медианах (например, у одного класса шире хвосты). Для этого добавляем **статистику
   Колмогорова–Смирнова D** = максимальное расстояние между накопленными распределениями (0…1).
5. Для категорий (бины позы) используем **V Крамера** (определение в шаге 6.2).

> **Почему не p-value и не t-тест.** При n ≈ 100 000 даже ничтожное различие даёт p < 0,001, а
> t-тест предполагает нормальность, которой нет. Решения принимаем по размеру эффекта.
>
> **Доверительный интервал (бутстрэп).** Чтобы понимать точность AUC, пересэмплируем данные
> с возвращением 200 раз. Пересэмплируем **целые группы сцен** (`scene_id`), а не отдельные лица:
> лица одного кадра и копии одного фото зависимы, и обычный бутстрэп дал бы слишком узкий интервал.
""")

code(r"""
from scipy.stats import mannwhitneyu, ks_2samp

def auc_fake_gt_real(x, y):
    # A = P(fake > real) + 0,5 P(равны) через статистику Манна-Уитни
    fake, real = x[y == 1], x[y == 0]
    u = mannwhitneyu(fake, real, alternative="two-sided").statistic
    return u / (len(fake) * len(real))

def effect_table(data, col, by=None):
    # Для каждой группы: n, медианы, AUC (симметричный), Cliff's delta, KS D
    groups = data.groupby(by, observed=True) if by else [("все", data)]
    rows = []
    for key, g in groups:
        g = g[[col, "y_fake"]].dropna()
        if g["y_fake"].nunique() < 2:
            continue
        a = auc_fake_gt_real(g[col].to_numpy(), g["y_fake"].to_numpy())
        rows.append({"группа": key, "n real": int((g["y_fake"] == 0).sum()), "n fake": int((g["y_fake"] == 1).sum()),
                     "медиана real": g.loc[g["y_fake"] == 0, col].median(), "медиана fake": g.loc[g["y_fake"] == 1, col].median(),
                     "AUC sym": max(a, 1 - a), "Cliff δ": 2 * a - 1,
                     "KS D": ks_2samp(g.loc[g["y_fake"] == 1, col], g.loc[g["y_fake"] == 0, col]).statistic})
    return pd.DataFrame(rows)

def cluster_bootstrap_auc(data, col, n_boot=200, seed=SEED):
    # 95% интервал симметричного AUC; пересэмплируем целые сцены (scene_id), а не отдельные лица.
    # Чтобы не склеивать тысячи маленьких таблиц, работаем с номерами строк:
    # строки сортируем по сцене, для каждой сцены знаем начало и длину её блока строк.
    g = data[[col, "y_fake", "scene_id"]].dropna().sort_values("scene_id")
    x, y = g[col].to_numpy(), g["y_fake"].to_numpy()
    _, starts, lengths = np.unique(g["scene_id"].to_numpy(), return_index=True, return_counts=True)
    r = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = r.integers(0, len(starts), len(starts))          # сцены с возвращением
        ln = lengths[pick]
        # номера строк выбранных сцен: для каждой сцены start, start+1, ..., start+len-1
        idx = np.repeat(starts[pick], ln) + np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
        if y[idx].min() != y[idx].max():
            a = auc_fake_gt_real(x[idx], y[idx])
            vals.append(max(a, 1 - a))
    return np.percentile(vals, [2.5, 97.5])

def fmt_effects(t):
    return t.style.format({"n real": "{:,.0f}", "n fake": "{:,.0f}", "медиана real": "{:.4g}", "медиана fake": "{:.4g}",
                           "AUC sym": "{:.3f}", "Cliff δ": "{:+.3f}", "KS D": "{:.3f}"}).background_gradient(
                               subset=["AUC sym"], cmap="Oranges", vmin=0.5, vmax=0.8)
""")

md(r"""
## 7.1 Вопрос 1. Соотношение лица и фона

**Величины.** `bbox_frac` = площадь рамки ÷ площадь кадра (0…1): «сколько кадра занимает лицо».
`face_side_px` = сторона лица в пикселях: «сколько деталей физически есть». Это разные вещи: лицо может
занимать малую долю огромного кадра и при этом иметь много пикселей.

### (а) Покрытие
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for c, ax, rng_ in [("bbox_frac", axes[0], (1e-5, 1)), ("face_side_px", axes[1], (4, 3000))]:
    bins = np.logspace(np.log10(rng_[0]), np.log10(rng_[1]), 70)
    for s in SPLITS:
        v = df.loc[df["split"] == s, c]
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=SPLIT_COLOR[s], label=f"{s}: медиана {v.median():.3g}")
    ax.set_xscale("log"); ax.set_xlabel(c + " (log)"); ax.legend(fontsize=8)
axes[0].set_title("Доля кадра под лицом: в Val лица заметно крупнее")
axes[1].set_title("Сторона лица в пикселях по сплитам")
axes[1].axvline(32, color="k", ls=":", lw=1); axes[1].axvline(64, color="k", ls=":", lw=1)
hb = axes[2].hexbin(df["cx"], df["cy"], gridsize=40, cmap="Blues", bins="log", extent=(0, 1, 0, 1))
axes[2].invert_yaxis(); axes[2].set_xlabel("cx (0 = левый край)"); axes[2].set_ylabel("cy (0 = верх)")
axes[2].set_title("Карта центров лиц: лица в верхней половине кадра, ближе к центру")
plt.colorbar(hb, ax=axes[2], label="лиц (log)")
plt.tight_layout(); plt.show()

cov = df.groupby("split")["bbox_frac"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().loc[SPLITS]
cov.columns = [f"bbox_frac p{int(q * 100)}" for q in cov.columns]
cov.style.format("{:.4f}")
""")

md(r"""
### (б) Смещение real ↔ fake и парадокс Симпсона

> **Термин. Парадокс Симпсона**: связь, видимая во всей выборке, исчезает или меняет знак внутри
> подгрупп. Причина: подгруппы различаются и составом (сколько в них real и fake), и средним значением
> признака. Классический пример: лечение кажется хуже в целом, но лучше в каждой группе тяжести болезни.

Гипотеза из предварительных замеров: во всём Train фейки крупнее (медиана 85 против 73 px), но внутри
смешанных кадров фейк в среднем **меньше** настоящего соседа. Проверяем на трёх уровнях:
весь сплит → внутри типов кадров → внутри одного кадра (парное сравнение).
""")

code(r"""
t_all = effect_table(df, "face_side_px", by="split")
t_ft = effect_table(df, "face_side_px", by=["split", "frame_type"])
display(Markdown("**Сторона лица: real vs fake по сплитам (весь сплит)**")); display(fmt_effects(t_all))
display(Markdown("**То же внутри типов кадров** (в all_real и all_fake только один класс, поэтому сравнение есть только у mixed)")); display(fmt_effects(t_ft))

# Уровень 3: внутри одного смешанного кадра. Отношение средних сторон fake / real в кадре.
mx = df[df["frame_type"] == "mixed"]
per_frame = mx.groupby(["split", "image_id", "label"])["face_side_px"].mean().unstack()
per_frame["ratio"] = per_frame["fake"] / per_frame["real"]
pr = per_frame.groupby("split")["ratio"].agg(["median", lambda r: (r < 1).mean(), "size"]).loc[SPLITS]
pr.columns = ["медиана отношения fake/real", "доля кадров, где fake мельче", "смешанных кадров"]
display(Markdown("**Внутри одного кадра**")); display(pr.style.format({"медиана отношения fake/real": "{:.3f}", "доля кадров, где fake мельче": "{:.1%}", "смешанных кадров": "{:,.0f}"}))
""")

code(r"""
# Почему так: состав. В кадрах all_fake лиц меньше и они крупнее, а real почти все живут в mixed.
comp_tab = df.groupby(["split", "label", "frame_type"]).agg(лиц=("face_id", "size"), медиана_px=("face_side_px", "median")).reset_index()
comp_tab["доля лиц класса"] = comp_tab["лиц"] / comp_tab.groupby(["split", "label"])["лиц"].transform("sum")
s0 = SPLITS[0]
ct = comp_tab[comp_tab["split"] == s0]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, val, title in [(axes[0], "доля лиц класса", f"{s0}: откуда берутся лица каждого класса"),
                       (axes[1], "медиана_px", f"{s0}: медиана стороны лица по типу кадра")]:
    for j, lab in enumerate(["real", "fake"]):
        c = ct[ct["label"] == lab].set_index("frame_type").reindex(["all_real", "mixed", "all_fake"])
        ax.bar(np.arange(3) + (j - 0.5) * 0.38, c[val], 0.38, color=PLOT_COLOR[lab], label=lab)
    ax.set_xticks(range(3), ["all_real", "mixed", "all_fake"]); ax.set_title(title); ax.legend()
overall = df[df["split"] == s0].groupby("label")["face_side_px"].median()
axes[1].axhline(overall["fake"], color=PLOT_COLOR["fake"], ls="--", lw=1)
axes[1].axhline(overall["real"], color=PLOT_COLOR["real"], ls="--", lw=1)
axes[1].text(2.45, overall["fake"], " fake в целом", color=PLOT_COLOR["fake"], fontsize=8, va="bottom")
axes[1].text(2.45, overall["real"], " real в целом", color=PLOT_COLOR["real"], fontsize=8, va="top")
plt.tight_layout(); plt.show()
""")

code(r"""
# Бутстрэп-интервалы AUC размера лица (кластеры = сцены) и bbox_frac
rows = []
for s in SPLITS:
    g = df[df["split"] == s]
    for c in ["face_side_px", "bbox_frac"]:
        a = auc_fake_gt_real(g[c].to_numpy(), g["y_fake"].to_numpy())
        lo, hi = cluster_bootstrap_auc(g, c, n_boot=100)
        rows.append({"сплит": s, "признак": c, "AUC sym": max(a, 1 - a), "95% ДИ": f"[{lo:.3f}; {hi:.3f}]"})
pd.DataFrame(rows).style.format({"AUC sym": "{:.3f}"})
""")

md(r"""
**Что видим.** _TODO_STEP7_1_
""")

md(r"""
## 7.2 Вопрос 2. Угол поворота головы

### (а) Покрытие: какие позы вообще есть
""")

code(r"""
okp = df[df["pose_ok"]]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
hb = axes[0].hexbin(okp["yaw"], okp["pitch"], gridsize=60, bins="log", cmap="Blues", extent=(-70, 70, -50, 50))
axes[0].set_xlabel("yaw, °"); axes[0].set_ylabel("pitch, °"); axes[0].set_title("Плотность поз yaw x pitch (все лица с позой)")
for v in (-45, -15, 15, 45):
    axes[0].axvline(v, color="gray", lw=0.8, ls=":")
plt.colorbar(hb, ax=axes[0], label="лиц (log)")
for lab in ["real", "fake"]:
    v = okp.loc[okp["label"] == lab, "abs_yaw"]
    axes[1].hist(v, bins=np.linspace(0, 70, 71), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: медиана {v.median():.1f}°")
    w = okp.loc[okp["label"] == lab, "roll"]
    axes[2].hist(w, bins=np.linspace(-60, 60, 61), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: σ {w.std():.1f}°")
axes[1].set_xlabel("|yaw|, °"); axes[1].legend(); axes[1].set_title("Распределение |yaw| по классам")
axes[2].set_xlabel("roll, °"); axes[2].legend(); axes[2].set_title("Наклон к плечу (roll) по классам")
plt.tight_layout(); plt.show()
""")

code(r"""
# Доли бинов позы по сплитам и классам (включая «не измерено») + V Крамера бин позы ↔ метка
pb = pd.crosstab([df["split"], df["label"]], df["pose_bin"], normalize="index").loc[SPLITS]
display(pb.style.format("{:.1%}"))
cnt = pd.crosstab([df["split"], df["pose_bin"]], df["label"]).loc[SPLITS]
cnt["хватает (>= 200 на класс)"] = (cnt[["real", "fake"]].min(axis=1) >= 200)
display(Markdown("**Число лиц в бинах (правило: выводы только при >= 200 лиц на класс)**")); display(cnt)
vrows = []
for s in SPLITS:
    g = df[df["split"] == s]
    vrows.append({"сплит": s, "V (бин позы, вкл. «не измерено»)": cramers_v(g["pose_bin"], g["label"]),
                  "V (только измеренные)": cramers_v(g.loc[g["pose_ok"], "pose_bin"].astype(str), g.loc[g["pose_ok"], "label"])})
display(pd.DataFrame(vrows).style.format(precision=3))
display(fmt_effects(effect_table(df[df["pose_ok"]], "abs_yaw", by="split")))
""")

code(r"""
# Сетки по бинам позы: 6 лиц на бин (по 3 real и 3 fake), лица >= 64 px
bins_names = ["анфас <15°", "полупрофиль 15-45°", "профиль >45°", "не измерено"]
fig, axes = plt.subplots(len(bins_names), 6, figsize=(13, 9.2))
for row_axes, b in zip(axes, bins_names):
    sel = []
    for lab in ["real", "fake"]:
        pool = df[(df["pose_bin"] == b) & (df["label"] == lab) & (df["face_side_px"] >= 64)]
        sel += [r for _, r in pool.sample(min(3, len(pool)), random_state=SEED).iterrows()]
    for ax in row_axes:
        ax.axis("off")
    for ax, r in zip(row_axes, sel):
        ax.imshow(crop_of(r, out=128))
        ax.set_title(f"{r['label'].upper()} " + ("" if pd.isna(r["yaw"]) else f"yaw {r['yaw']:.0f}°"), fontsize=8, color=PLOT_COLOR[r["label"]])
    row_axes[0].text(-10, 64, b, rotation=90, ha="right", va="center", fontsize=9)
fig.suptitle("Примеры по бинам позы (3 real + 3 fake на ряд)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Что видим.** _TODO_STEP7_2_

## 7.3 Вопрос 3. «Только анфас?»

_TODO_STEP7_3_
""")

md(r"""
## 7.4 Вопрос 4. Освещение

**Величины.** `face_L_mean` (общая светлота лица), `lr_asym` (боковой свет: левая половина минус правая),
`overexp` / `underexp` (доли засвеченных и «провалившихся в чёрное» пикселей), `bg_L_mean` (свет фона).
Схем освещения, как в DeeperForensics, у нас нет: свет мы не контролируем, только измеряем. Поэтому
главный инструмент: **стратификация** по терцилям светлоты (три равные по численности группы).

### (а) Покрытие
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for lab in ["real", "fake"]:
    v = df.loc[df["label"] == lab, "face_L_mean"]
    axes[0].hist(v, bins=np.linspace(0, 100, 60), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: медиана {v.median():.1f}")
    w = df.loc[df["label"] == lab, "lr_asym"].clip(-40, 40)
    axes[1].hist(w, bins=np.linspace(-40, 40, 60), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab], label=f"{lab}: |Δ|>10 у {(w.abs() > 10).mean():.0%}")
axes[0].set_xlabel("L* лица (0 = чёрный, 100 = белый)"); axes[0].legend(); axes[0].set_title("Светлота лица")
axes[1].set_xlabel("L* слева - L* справа"); axes[1].legend(); axes[1].set_title("Асимметрия света (боковой свет)")
hb = axes[2].hexbin(df["bg_L_mean"], df["face_L_mean"], gridsize=50, bins="log", cmap="Blues", extent=(0, 100, 0, 100))
axes[2].plot([0, 100], [0, 100], color="k", lw=0.8, ls="--")
axes[2].set_xlabel("L* фона вокруг лица"); axes[2].set_ylabel("L* лица"); axes[2].set_title("Свет лица и фона связаны (контровой свет ниже диагонали)")
plt.colorbar(hb, ax=axes[2], label="лиц (log)")
plt.tight_layout(); plt.show()
ex = df.groupby(["split", "label"])[["overexp", "underexp"]].agg(lambda s: (s > 0.05).mean()).loc[SPLITS]
ex.columns = ["доля лиц с > 5% засвеченных пикселей", "доля лиц с > 5% чёрных пикселей"]
ex.style.format("{:.2%}")
""")

md(r"""
### (б) Смещение real ↔ fake по световым признакам
""")

code(r"""
light_rows = []
for c in ["face_L_mean", "face_L_std", "lr_asym", "bg_L_mean", "overexp", "underexp", "ita"]:
    t = effect_table(df, c, by="split"); t.insert(0, "признак", c); light_rows.append(t)
light = pd.concat(light_rows, ignore_index=True)
display(fmt_effects(light))
# То же внутри смешанных кадров: свет и камера общие, остаётся только то, что меняет подмена
light_mx = pd.concat([effect_table(df[df["frame_type"] == "mixed"], c, by="split").assign(признак=c)
                      for c in ["face_L_mean", "lr_asym", "ita"]], ignore_index=True)
display(Markdown("**Только смешанные кадры**")); display(fmt_effects(light_mx))
""")

code(r"""
# Связь ITA со светом: если ITA сильно следует за L*, это мера освещения, а не тона кожи
from scipy.stats import spearmanr
r1 = spearmanr(df["ita"], df["face_L_mean"], nan_policy="omit")[0]
r2 = spearmanr(df["ita"], df["bg_L_mean"], nan_policy="omit")[0]
cats = pd.cut(df["ita"], [-90, -30, 10, 28, 41, 55, 90], labels=["тёмная <-30", "смуглая -30..10", "загорелая 10..28",
                                                              "средняя 28..41", "светлая 41..55", "очень светлая >55"])
dist = pd.crosstab(df["label"], cats, normalize="index")
display(Markdown(f"ρ Спирмена: ITA ↔ L* лица = **{r1:.2f}**, ITA ↔ L* фона = **{r2:.2f}**"))
display(Markdown("**Категории ITA по шкале Chardon (доли лиц с измеренным ITA)**")); display(dist.style.format("{:.1%}"))
""")

code(r"""
# Терцили светлоты: 6 лиц на терциль (3 real + 3 fake)
df["light_tercile"] = pd.qcut(df["face_L_mean"], 3, labels=["тёмные", "средние", "светлые"])
fig, axes = plt.subplots(3, 6, figsize=(13, 7))
for row_axes, t in zip(axes, ["тёмные", "средние", "светлые"]):
    sel = []
    for lab in ["real", "fake"]:
        pool = df[(df["light_tercile"] == t) & (df["label"] == lab) & (df["face_side_px"] >= 64)]
        sel += [r for _, r in pool.sample(3, random_state=SEED).iterrows()]
    for ax, r in zip(row_axes, sel):
        ax.imshow(crop_of(r, out=128)); ax.axis("off")
        ax.set_title(f"{r['label'].upper()} L*={r['face_L_mean']:.0f}", fontsize=8, color=PLOT_COLOR[r["label"]])
    row_axes[0].text(-10, 64, t, rotation=90, ha="right", va="center", fontsize=10)
fig.suptitle("Терцили светлоты лица (3 real + 3 fake в ряду)")
plt.tight_layout(); plt.show()
print(pd.crosstab(df["split"], df["light_tercile"], normalize="index").loc[SPLITS].round(3))
""")

md(r"""
**Что видим.** _TODO_STEP7_4_
""")

md(r"""
## 7.5 Остальные атрибуты: есть ли ещё смещения?

Для полноты прогоняем ту же таблицу эффектов по всем числовым атрибутам в Train. Это не шорткат-тест
(он будет в части 2, шаг 8, с многомерной моделью и групповой кросс-валидацией), а одномерный «радар».

> **Множественные сравнения.** Мы смотрим около 15 признаков × 3 сплита. Часть «эффектов» может быть
> случайной. Поэтому опираемся на размер эффекта (AUC, δ) и согласие между сплитами, а не на p-value.
""")

code(r"""
radar_cols = ["face_side_px", "bbox_frac", "mask_frac_of_bbox", "cx", "cy", "n_faces_in_frame", "abs_yaw", "pitch", "roll",
              "face_L_mean", "face_L_std", "bg_L_mean", "lr_asym", "ita", "sharp_lap", "noise_est", "hf_ratio"]
radar = []
for c in radar_cols:
    for s in SPLITS:
        g = df[df["split"] == s][[c, "y_fake"]].dropna()
        a = auc_fake_gt_real(g[c].to_numpy(), g["y_fake"].to_numpy())
        radar.append({"признак": c, "сплит": s, "AUC sym": max(a, 1 - a), "Cliff δ": 2 * a - 1})
radar = pd.DataFrame(radar)
piv = radar.pivot(index="признак", columns="сплит", values="AUC sym")[SPLITS].sort_values(SPLITS[0], ascending=False)
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(piv.values, cmap="Oranges", vmin=0.5, vmax=0.8, aspect="auto")
ax.set_xticks(range(len(SPLITS)), SPLITS); ax.set_yticks(range(len(piv)), piv.index)
for (i, j), v in np.ndenumerate(piv.values):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.7 else "black")
plt.colorbar(im, ax=ax, label="симметричный AUC (0,5 = нет связи)")
ax.set_title("Одномерный «радар»: какие атрибуты сами по себе подсказывают метку")
plt.tight_layout(); plt.show()

# Проверка устойчивости: то же на «уникальных» лицах (одна строка на исходное лицо и метку),
# чтобы повторы одинаковых real-лиц в копиях фото не раздували числа
uniq = df.drop_duplicates(["face_src_id", "label"])
chk = []
for c in ["face_side_px", "sharp_lap", "hf_ratio", "abs_yaw", "face_L_mean"]:
    g = uniq[uniq["split"] == SPLITS[0]][[c, "y_fake"]].dropna()
    a = auc_fake_gt_real(g[c].to_numpy(), g["y_fake"].to_numpy())
    chk.append({"признак": c, f"AUC sym, все лица {SPLITS[0]}": piv.loc[c, SPLITS[0]], "AUC sym, без повторов": max(a, 1 - a)})
pd.DataFrame(chk).style.format(precision=3)
""")

code(r"""
# Резкость и высокие частоты зависят от размера лица. Смещение остаётся внутри бинов размера?
inner = []
for c in ["sharp_lap", "hf_ratio", "noise_est"]:
    t = effect_table(df[df["split"] == SPLITS[0]], c, by="size_bin"); t.insert(0, "признак", c); inner.append(t)
fmt_effects(pd.concat(inner, ignore_index=True))
""")

md(r"""
**Что видим.** _TODO_STEP7_5_
""")

md(r"""
## 7.6 Итог шага 7: что представлено, что смещено, что делаем

_TODO_STEP7_SUMMARY_
""")

# =====================================================================
# ИТОГ ЧАСТИ 1
# =====================================================================
md(r"""
---
# Итог части 1

_TODO_FINAL_
""")
