# Ячейки ноутбука EDA: введение, описание датасета, шаги 1-3.
CELLS = []


def md(t):
    CELLS.append(("md", t))


def code(t):
    CELLS.append(("code", t))


# =====================================================================
# ВВЕДЕНИЕ
# =====================================================================
md(r"""
# Детекция дипфейков на фото лиц: единый ноутбук проекта

**Годовой проект, НИУ ВШЭ, магистратура «Искусственный интеллект», 2026–2027.** Автор: Андрей Устамчук.

Этот ноутбук ведётся весь год. Он растёт по частям, по одной на чекпойнт, и запускается целиком
сверху вниз: тяжёлые расчёты сохраняются в кэш, поэтому повторный запуск идёт быстро. Каждая
следующая часть опирается на выводы предыдущей, логика везде одна: что знаем, что проверяем и
зачем, что получилось, что из этого делаем.

| Часть | Что внутри | Чекпойнт | Статус |
| --- | --- | --- | --- |
| **1. Разведочный анализ данных** | разделы 1–8, итог части, приложение с техническими проверками | 2 | готово |
| **2. Первые модели** | разделы 9–17: метрика, простые модели на двух видах признаков, базовая нейросеть, кривая обучения, разбор ошибок, аугментации | 3 | готово |
| 3. Сервис | путь одного фото от загрузки до ответа | 4 | далее |
| 4. Лучшие признаки и больше данных | другие сети-основы, новые источники данных, калибровка | 5 | весна |
| 5. Дообучение нейросети | рецепт GenD, сравнение способов и архитектур | 6 | весна |
| 6. Итог года | анализ ошибок, устойчивость, итоговый экзамен | 7 | весна |

---

# Часть 1. Разведочный анализ данных OpenForensics

**Задача проекта: по фото лица определить, есть ли признаки подделки.**
Датасет: OpenForensics (Le et al., ICCV 2021), оригинальная версия с Zenodo (запись 5528418, CC BY 4.0).

### Задача и главный вопрос

Модель должна по фото лица отвечать: настоящее лицо (**real**) или подделка (**fake**). Главный риск
такой задачи называется **шорткат**: модель учится не на следах подделки, а на побочном признаке,
который случайно связан с меткой в обучающих данных. Например, если поддельные лица в среднем крупнее
настоящих, модель выучит размер лица, покажет отличный результат на нашем датасете и провалится на
реальных фото. Поэтому главный вопрос этого анализа:

> **Что, кроме самой подделки, отличает в данных real от fake, и что с этим делать?**

Отдельно разбираем четыре условия съёмки, от которых зависит, где модели можно будет верить: **какую
долю кадра занимает лицо (лицо и фон), под каким углом повёрнута голова, только ли анфас в данных и какое
освещение.** На каждый вопрос отвечаем в двух смыслах:
«что вообще есть в данных» и «различается ли это у real и fake».

### Порядок анализа

1. **Датасет**: что лежит в данных, как сделаны фейки, базовая статистика и баланс классов.
2. **Дубли и утечки**: нет ли одних и тех же фото в обучении и тесте (иначе все метрики ложные).
3. **Объект анализа и надёжность меток**: что подаём модели и где метка может врать.
4. **Визуальный осмотр**: как выглядят подделки вблизи.
5. **Анкета на каждое лицо**: превращаем лицо в строку чисел (поза, свет, чёткость).
6. **Проверка анкеты**: типичные значения, пропуски, ошибки и выбросы.
7. **Условия съёмки**: лицо и фон, угол, анфас, освещение.
8. **Единое правило подготовки лица**: как вырезать лицо, чтобы сама нарезка не подсказывала метку и
   подходила для других датасетов и сервиса.

Шаги 1–4 отвечают на вопрос «можно ли доверять данным», шаги 5–7 на вопрос «чем real и fake
различаются помимо подделки», шаг 8 на вопрос «что именно получит модель». В конце итог части,
опасные моменты и решения для обучения. Сами модели начинаются в части 2. Технические проверки (чтение файлов, EXIF, JPEG, геометрия
разметки) вынесены в **приложение**.

**Цвета.** На фото рамка real **зелёная** с буквой **R**, рамка fake **красная** с буквой **F**,
маска лица закрашена тем же цветом. На графиках real бирюзово-зелёный, fake оранжевый (эта пара
различима и при нарушениях цветового зрения).
""")

md(r"""
### Методы анализа, взятые из литературы

Методы ниже стандартны для аудита датасетов дипфейков и встроены в анализ там, где они нужны.

| Метод | Откуда | Зачем он нам |
| --- | --- | --- |
| Паспорт датасета: источник, состав, способ создания | Datasheets for Datasets (Gebru et al., 2021) | понимать, что именно называется фейком |
| Поиск дублей: перцептивный хэш, затем проверка пикселями | Barz & Denzler 2020 (дубли train/test в CIFAR) | утечка завышает метрики |
| Деление данных по группам (люди, исходные фото), а не по картинкам | DFDC 2020, DeeperForensics 2020 | честная кросс-валидация |
| Кроп ×1,3 вокруг лица, 256×256 | FaceForensics++ 2019, DeepfakeBench 2023 | сравнимость со статьями |
| Проверка формата файлов (JPEG, размер) как шортката | «Fake or JPEG?» (Grommelt et al., 2024) | самый частый шорткат в датасетах генерации |
| Атрибуты лиц с отдельной категорией «не измерено» | Xu et al. 2022; Lutz & Bassett 2021 | ошибки измерителя не должны маскироваться под данные |
| Описательная таблица и проверка баланса групп (SMD) | стандарт эконометрики и оценки причинных эффектов (Austin, 2009) | видно, чем различаются real и fake помимо подделки |
| Сравнения внутри подгрупп (парадокс Симпсона) | Trinh & Liu 2021 | общий вывод может перевернуться внутри групп |
""")

md(r"""
### Как воспроизвести (техническая часть)

**Без датасета ноутбук можно читать:** все выходы (таблицы, графики) сохранены.

**Окружение.** Python 3.13, версии библиотек в `requirements.txt`. Основные:

| Библиотека | Версия | Для чего |
| --- | --- | --- |
| numpy / pandas / scipy / statsmodels | 2.5.4 / 3.0.6 / 1.18.1 / 0.15.0 | таблицы и статистика |
| scikit-learn | 1.9.1 | логистическая регрессия, ROC-AUC |
| opencv-contrib-python | 5.0.0.93 | чтение кадров, кропы, детектор лиц YuNet |
| mediapipe | 1.1.0 | поза головы (478 точек лица) |
| torch / torchvision | 2.14.1 / 0.29.1 | ResNet-18 (веса ImageNet, скачиваются при первом запуске) |
| umap-learn | 0.5.12 | карта «описаний» лиц в разделе 15 |
| matplotlib / seaborn | 3.11.2 / 0.13.2 | графики |

Установка: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`.

**Железо, на котором всё посчитано.** Apple M4 Pro, 24 ГБ памяти; нейросеть учится на встроенной
видеокарте (PyTorch MPS), на обычном процессоре тоже работает, но в разы медленнее. Диск: данные без
Test-Challenge около 31 ГБ, кэши кропов для раздела 8 и части 2 около 30 ГБ.
""")

code(r"""
import sys, json, time, subprocess, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, cv2
from IPython.display import display, Markdown
from scipy.stats import chi2_contingency, spearmanr, mannwhitneyu, ks_2samp
from statsmodels.stats.proportion import proportion_confint

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from of_data import (SPLITS, CACHE, RESULTS, IMAGES, ANNOT, PLOT_COLOR, SPLIT_COLOR, SEED, BOX_RGB,
                     load_all, read_rgb, polygon_mask, polygon_area, crop_face, square_box, draw_faces, dhash)
from of_dedup import close_pairs, pixel_check, groups_from_pairs, iou

warnings.filterwarnings("ignore", category=FutureWarning)
rng = np.random.default_rng(SEED)
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", "{:,.3f}".format)
get_ipython().run_line_magic("config", "InlineBackend.figure_formats = ['jpeg']")
get_ipython().run_line_magic("config", "InlineBackend.print_figure_kwargs = {'pil_kwargs': {'quality': 88}, 'bbox_inches': 'tight'}")
mpl.rcParams.update({"figure.dpi": 90, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.titlesize": 11})

# Разметка (JSON) и кэши тяжёлых расчётов. Если кэша нет, скрипт посчитает его заново.
frames, faces = load_all()
for script, name in [("of_scan.py", "scan_frames"), ("of_unlabeled.py", "yunet_frames"), ("of_attributes.py", "attr_raw")]:
    for s in SPLITS:
        if not (CACHE / f"{name}_{s}.parquet").exists():
            subprocess.run([sys.executable, str(ROOT / "src" / script), s], check=True)
read = lambda name: pd.concat([pd.read_parquet(CACHE / f"{name}_{s}.parquet").assign(split=s) for s in SPLITS], ignore_index=True)
frames = frames.merge(read("scan_frames"), on=["split", "image_id"], how="left", validate="one_to_one")
faces = faces.merge(read("scan_faces"), on=["split", "face_id"], how="left", validate="one_to_one")
thumbs = np.concatenate([np.load(CACHE / f"thumbs_{s}.npy") for s in SPLITS])            # кадры 64x64
face_thumbs = np.concatenate([np.load(CACHE / f"face_thumbs_{s}.npy") for s in SPLITS])  # лица 32x32
det = read("yunet_frames")
attr_raw = read("attr_raw")

# Производные столбцы, которые нужны везде
faces = faces.merge(frames[["split", "image_id", "width", "height"]], on=["split", "image_id"])
faces["face_side_px"] = np.sqrt(faces["w"] * faces["h"])                          # сторона лица, px
faces["bbox_frac"] = faces["w"] * faces["h"] / (faces["width"] * faces["height"])   # доля кадра под лицом
comp = faces.groupby(["split", "image_id"])["category_id"].agg(n_faces="size", n_fake="sum").reset_index()
comp["frame_type"] = np.select([comp["n_fake"] == 0, comp["n_fake"] == comp["n_faces"]], ["all_real", "all_fake"], "mixed")
frames = frames.merge(comp, on=["split", "image_id"])
faces = faces.merge(comp[["split", "image_id", "n_faces", "frame_type"]].rename(columns={"n_faces": "n_faces_in_frame"}),
                    on=["split", "image_id"])
SIZE_NAMES = ["<32", "32-64", "64-128", "128-256", ">=256"]
faces["size_bin"] = pd.cut(faces["face_side_px"], [0, 32, 64, 128, 256, np.inf], labels=SIZE_NAMES, right=False)

# Быстрый доступ: лица кадра, путь кадра, кроп лица по строке таблицы
faces_by_frame = {k: g for k, g in faces.groupby(["split", "image_id"])}
path_of = dict(zip(zip(frames["split"], frames["image_id"]), frames["path"]))
def frame_img(split, image_id):
    return read_rgb(path_of[(split, image_id)])
def crop_of(r, scale=1.3, out=160, box=None):
    x, y, w, h = box if box is not None else (r["x"], r["y"], r["w"], r["h"])
    return crop_face(frame_img(r["split"], r["image_id"]), x, y, w, h, scale=scale, out=out)
print(f"{len(frames):,} кадров, {len(faces):,} лиц; кэши загружены")
""")

md(r"""
### Обозначения признаков

Справка, к которой можно возвращаться. Строка таблицы данных = одно лицо; признаки ниже мы посчитали сами
по разметке и по пикселям (подробно в шаге 5).

| Признак | Что значит | Единицы, диапазон |
| --- | --- | --- |
| `label`, `y_fake` | метка лица: настоящее (real, 0) или подменённое (fake, 1) | |
| `split` | часть датасета: Train (обучение), Val, Test-Dev (проверка) | |
| **Геометрия (из разметки)** | | |
| `face_side_px` | размер лица = √(ширина × высота рамки) | пиксели |
| `size_bin` | группа размера лица | < 32, 32–64, 64–128, 128–256, ≥ 256 px |
| `bbox_frac` | какую долю площади кадра занимает рамка лица | 0…1 |
| `cx`, `cy` | где центр лица в кадре | 0 = левый / верхний край, 1 = правый / нижний |
| `n_faces_in_frame` | сколько размеченных лиц на фото | штук |
| `frame_type` | тип фото: все лица настоящие / смешанное / все подменённые | |
| `mask_frac_of_bbox` | какую часть рамки занимает точный контур лица (маска) | 0…1 |
| `source_id`, `face_src_id` | номер исходного фото и номер «одного и того же лица» в его копиях (шаг 2) | |
| **Поза (прибор MediaPipe)** | | |
| `yaw`, `pitch`, `roll` | поворот головы влево-вправо, наклон вверх-вниз, наклон к плечу | градусы |
| `abs_yaw`, `pose_bin` | модуль поворота и группа: анфас < 15°, полупрофиль 15–45°, профиль > 45°, не измерено | градусы |
| `yn_yaw_proxy` | грубый поворот по второму прибору (YuNet): смещение носа от середины глаз | 0 = прямо |
| **Свет (по пикселям внутри контура лица)** | | |
| `face_L_mean`, `face_L_std` | средняя светлота лица и её разброс | L\*: 0 = чёрный, 100 = белый |
| `bg_L_mean` | светлота фона вокруг лица | L\* |
| `lr_asym` | левая половина лица минус правая: боковой свет | L\*; больше 10 по модулю = заметный |
| `overexp`, `underexp` | доля засвеченных и почти чёрных пикселей лица | 0…1 |
| `ita` | светлота кожи по щекам (шкала дерматологов) | градусы; сильно зависит от освещения |
| **Качество картинки (по кропу лица 128×128)** | | |
| `sharp_lap` | чёткость краёв (разброс отклика фильтра Лапласа) | больше = резче |
| `noise_est` | зернистость, оценка шума | больше = шумнее |
| `hf_ratio` | доля самой мелкой ряби и деталей (энергия спектра в верхней трети частот) | 0…1 |
| **Флаги проблемных лиц** | | |
| `ann_conflict`, `ann_double` | одно лицо размечено дважды: с разными метками / с одной (шаг 3.7) | да / нет |
| `neighbor_opposite_1.3` | в кроп лица попадает сосед с другой меткой (шаг 3.2) | да / нет |
| `yunet_found` | независимый детектор лиц нашёл это лицо (шаг 3.6) | да / нет |
| `tiny` | лицо меньше 32 px (шаг 3.5) | да / нет |
| `leak_any` | та же сцена или тот же человек есть в другой части датасета (шаг 2.2) | да / нет |
""")

# =====================================================================
# ШАГ 1. ДАТАСЕТ
# =====================================================================
md(r"""
---
# 1. Датасет: что лежит в данных

## 1.1 Первый взгляд на датасет

OpenForensics состоит из **обычных любительских фотографий людей** из Google Open Images (фото с Flickr):
групповые снимки на мероприятиях, семейные праздники, селфи, портреты, сцены с толпой. На каждом фото
одно или несколько лиц. Часть лиц авторы **заменили** лицами несуществующих людей, нарисованными
нейросетью, а часть оставили настоящими. Поэтому **метка стоит на лице, а не на фото**: на одном кадре
рядом бывают и real, и fake.

К каждому кадру прилагается разметка (JSON): для каждого лица рамка, точный контур (маска) и метка.
**Сами файлы картинок рамок не содержат**: рамки и маски ниже рисует наш код по разметке.

Данные разделены авторами на три части: **Train**, **Val** и **Test-Dev**. Мы учим модели и подбираем настройки
только на Train, а Val и Test-Dev оставляем для проверки (раздел 9).
""")

code(r"""
# По два случайных кадра из каждого сплита: так выглядят данные (рамки и маски нарисованы по разметке)
pick = pd.concat([frames[frames["split"] == s].sample(2, random_state=SEED + k) for k, s in enumerate(SPLITS)])
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
for ax, (_, fr) in zip(axes.T.ravel(), pick.iterrows()):
    g = faces_by_frame[(fr["split"], fr["image_id"])]
    ax.imshow(draw_faces(frame_img(fr["split"], fr["image_id"]), g)); ax.axis("off")
    ax.set_title(f"{fr['split']}: {(g['label'] == 'real').sum()} real, {(g['label'] == 'fake').sum()} fake", fontsize=10)
fig.suptitle("Кадры OpenForensics: зелёная рамка R = настоящее лицо, красная F = подменённое (рисуем по разметке)", fontsize=12)
plt.tight_layout(); plt.show()
""")

md(r"""
## 1.2 Как сделаны фейки

По статье OpenForensics конвейер такой: (1) на фото находят лица и ставят на каждом 68 опорных точек
(брови, глаза, нос, рот, овал); (2) проверяют, «годится» ли лицо для подмены: достаточно крупное, чёткое,
качественное, плюс случайный выбор; (3) нейросеть кодирует лицо в вектор чисел, вектор случайно
меняют, и генератор (GAN, авторы брали два таких) рисует **новое лицо несуществующего человека** 512×512 в тех же условиях;
(4) детектор XceptionNet проверяет результат: если он распознал подделку, лицо выбрасывают и рисуют
заново; (5) новое лицо возвращают в исходную позу, подгоняют по цвету и вклеивают так, чтобы шов был незаметен
(пуассоновское смешивание). Вклеивают либо область внутри 68 точек, либо всё лицо по маске.

Что из этого важно для анализа:
- **все фейки сделаны одним способом подмены** 2021 года: два GAN и одна схема вклейки с двумя видами маски. Каким из двух GAN
  нарисовано лицо, в разметке не указано. Поэтому перенос на незнакомые способы подмены внутри датасета
  проверить нельзя, только на других наборах;
- **подменяли только «пригодные» лица** (крупные и чёткие), значит, размер и резкость real и fake могут
  различаться по построению: это кандидаты в шорткаты, размер проверяем в 1.5 и 7.1, резкость в 7.5;
- **в датасете только фейки, обманувшие XceptionNet**: на простых Xception-подобных моделях этот
  датасет искусственно труднее.
""")

md(r"""
## 1.3 Состав по сплитам

Одна таблица со всем, что нужно знать о размере данных. **Доля real** дана с 95% доверительным
интервалом Уилсона (стандартный интервал для доли).
""")

code(r"""
fpf = frames.groupby("split")["n_faces"]
tab = pd.DataFrame({
    "кадров": frames.groupby("split").size(),
    "лиц": faces.groupby("split").size(),
    "real": faces[faces["label"] == "real"].groupby("split").size(),
    "fake": faces[faces["label"] == "fake"].groupby("split").size(),
    "лиц на кадр: среднее": fpf.mean(), "медиана": fpf.median(), "макс": fpf.max(),
    "ГБ кадров": [sum(p.stat().st_size for p in (IMAGES / s).glob("*.jpg")) / 1e9 for s in sorted(SPLITS)],
    "МБ разметки": [(ANNOT / f"{s}_poly.json").stat().st_size / 1e6 for s in sorted(SPLITS)],
}).loc[SPLITS]
lo, hi = proportion_confint(tab["real"], tab["лиц"], method="wilson")
tab.insert(4, "доля real [95% ДИ]", [f"{r / n:.1%} [{a:.1%}; {b:.1%}]" for r, n, a, b in zip(tab["real"], tab["лиц"], lo, hi)])
tab.insert(5, "fake : real", tab["fake"] / tab["real"])
tab.loc["Всего"] = [len(frames), len(faces), (faces["label"] == "real").sum(), (faces["label"] == "fake").sum(),
                    f"{(faces['label'] == 'real').mean():.1%}", (faces["label"] == "fake").sum() / (faces["label"] == "real").sum(),
                    frames["n_faces"].mean(), frames["n_faces"].median(), frames["n_faces"].max(),
                    tab["ГБ кадров"].sum(), tab["МБ разметки"].sum()]
display(tab.style.format({"кадров": "{:,.0f}", "лиц": "{:,.0f}", "real": "{:,.0f}", "fake": "{:,.0f}", "fake : real": "{:.2f}",
                          "лиц на кадр: среднее": "{:.2f}", "медиана": "{:.0f}", "макс": "{:.0f}", "ГБ кадров": "{:.1f}", "МБ разметки": "{:.0f}"}))

# Одинакова ли доля real в сплитах? Хи-квадрат однородности и V Крамера (сила связи «сплит - метка», 0..1)
ct = pd.crosstab(faces["split"], faces["label"])
chi2, p, dof, _ = chi2_contingency(ct)
print(f"Хи-квадрат = {chi2:,.0f}, p = {p:.1e}; V Крамера = {np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))):.3f}")
""")

md(r"""
**Как устроена разметка.** JSON в стандартном формате COCO: список кадров (`images`) и список лиц
(`annotations`). Одна запись лица выглядит так:
""")

code(r"""
with open(ANNOT / "Val_poly.json") as f:
    coco_val = json.load(f)
ann = dict(coco_val["annotations"][0])
ann["segmentation"] = [poly[:10] + ["..."] for poly in ann["segmentation"]]
print("кадр:", coco_val["images"][0])
print("лицо:", json.dumps(ann, ensure_ascii=False))
del coco_val
""")

md(r"""
| Поле | Что означает |
| --- | --- |
| `image_id` | на каком кадре лицо (номер внутри сплита) |
| `category_id` | **метка**: 0 = real, 1 = fake |
| `bbox` | рамка лица [x, y, ширина, высота] в пикселях |
| `segmentation` | контур лица (маска) как многоугольник [x1, y1, x2, y2, ...]; у fake это область, которую нарисовал генератор |
| `area` | площадь маски в пикселях |

Ключи уникальны, каждое лицо ссылается на существующий кадр, метки только 0 и 1 (проверки в приложении A4).
""")

md(r"""
## 1.4 Что известно о данных до анализа

Ниже факты из статьи и из технических проверок (приложение) и то, что из них следует.

| Факт | Источник | Следствие для анализа |
| --- | --- | --- |
| Фото из Open Images, 45 473 исходных фото после фильтрации | статья | исходных фото меньше, чем кадров: одно фото использовано несколько раз (проверяем в шаге 2) |
| Почти все кадры уменьшены до 1024 px по длинной стороне (99,0–99,3%) | приложение A1 | размер кадра одинаков, **шорткатом быть не может** |
| Все файлы JPEG качества 100 со стандартными таблицами, EXIF нет ни у одного | приложение A1 | сжатие файла и метаданные **не отличают** real от fake |
| Геометрия разметки чистая: рамки в кадре, маски внутри рамок | приложение A2 | можно доверять размерам лиц из JSON |
| В JSON на 0,3% лиц меньше, чем в таблице статьи; 288 кадров Train лежат в архиве без разметки | приложение A3 | используем JSON; 288 кадров без меток исключаем |
| Сплит по статье «случайный 60:10:30» | статья | проверяем ниже: доли классов в сплитах разные |

Отдельно: Kaggle-версию этого датасета я проверял раньше: там 27% дублей и 604 группы, где одна и та
же картинка помечена и real, и fake. Поэтому в оригинале дубли проверяем в первую очередь (шаг 2).
""")

md(r"""
## 1.5 Описательная статистика и баланс real / fake

**Что делаем.** Строим одну сводную таблицу по сплитам и классам, как это принято в эконометрике
(«Table 1»), и проверяем **баланс**: различаются ли real и fake по признакам, которые к подделке
отношения не имеют (размер лица, его положение в кадре, число лиц на фото).

**Мера дисбаланса: SMD** (standardized mean difference) = (среднее у fake − среднее у real) ÷ общее
стандартное отклонение. Это разница средних «в сигмах»: 0 = группы одинаковы, |SMD| > 0,1 принято
считать заметным дисбалансом (Austin, 2009). Скошенные величины (размеры) берём в логарифме.

**Почему здесь.** Если real и fake различаются уже по геометрии из разметки, это первый кандидат в
шорткат, и дальше все сравнения нужно делать с поправкой на него.
""")

code(r"""
faces["log_face_side"] = np.log10(faces["face_side_px"])
faces["log_bbox_frac"] = np.log10(faces["bbox_frac"])
faces["cx"] = (faces["x"] + faces["w"] / 2) / faces["width"]
faces["cy"] = (faces["y"] + faces["h"] / 2) / faces["height"]
faces["in_mixed"] = faces["frame_type"] == "mixed"
faces["tiny"] = faces["face_side_px"] < 32

def smd(g, col):
    a, b = g.loc[g["label"] == "fake", col], g.loc[g["label"] == "real", col]
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)

covs = {"сторона лица, px (лог)": "log_face_side", "доля кадра под лицом (лог)": "log_bbox_frac",
        "лиц на кадре": "n_faces_in_frame", "центр лица по x": "cx", "центр лица по y": "cy",
        "лицо из смешанного кадра": "in_mixed", "лицо < 32 px": "tiny"}
rows = []
for s in SPLITS:
    g = faces[faces["split"] == s]
    for name, col in covs.items():
        r = g[g["label"] == "real"][col].astype(float); f = g[g["label"] == "fake"][col].astype(float)
        rows.append({"сплит": s, "признак": name, "real: среднее": r.mean(), "real: σ": r.std(),
                     "fake: среднее": f.mean(), "fake: σ": f.std(), "SMD": smd(g.assign(**{col: g[col].astype(float)}), col)})
table1 = pd.DataFrame(rows)
med = faces.groupby(["split", "label"])["face_side_px"].median().unstack().loc[SPLITS]
display(table1.set_index(["сплит", "признак"]).style.format(precision=3).format({"SMD": "{:+.2f}"})
        .map(lambda v: "background-color: #fde0c5" if isinstance(v, float) and abs(v) > 0.1 else "", subset=["SMD"]))
print("Медиана стороны лица, px (real / fake):", {s: f"{med.loc[s, 'real']:.0f} / {med.loc[s, 'fake']:.0f}" for s in SPLITS})
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1, 1.2, 1.4]})
# (а) доля real с 95% ДИ
share = tab.loc[SPLITS, "real"] / tab.loc[SPLITS, "лиц"]
lo, hi = proportion_confint(tab.loc[SPLITS, "real"], tab.loc[SPLITS, "лиц"], method="wilson")
axes[0].bar(SPLITS, share, color=[SPLIT_COLOR[s] for s in SPLITS], yerr=[share - lo, hi - share], capsize=4)
axes[0].axhline(0.5, color="k", ls="--", lw=0.8)
for i, v in enumerate(share):
    axes[0].text(i, v + 0.02, f"{v:.0%}", ha="center")
axes[0].set_ylim(0, 0.75); axes[0].set_ylabel("доля real-лиц"); axes[0].set_title("Доля real: от 56% в Train до 31% в Val")
# (б) число лиц на кадре
for s in SPLITS:
    v = frames.loc[frames["split"] == s, "n_faces"].clip(upper=10).value_counts(normalize=True).sort_index()
    axes[1].plot(v.index, v.values, marker="o", ms=4, lw=2, color=SPLIT_COLOR[s], label=s)
axes[1].set_xticks(range(1, 11), [str(i) for i in range(1, 10)] + ["10+"])
axes[1].set_xlabel("лиц на кадре"); axes[1].set_ylabel("доля кадров"); axes[1].legend()
axes[1].set_title("В Train больше групповых фото")
# (в) график баланса (love plot): SMD каждого признака в каждом сплите
names = list(covs)
for k, s in enumerate(SPLITS):
    v = table1[table1["сплит"] == s].set_index("признак").loc[names, "SMD"]
    axes[2].scatter(v.values, np.arange(len(names)) + (k - 1) * 0.2, color=SPLIT_COLOR[s], s=40, label=s, zorder=3)
axes[2].axvspan(-0.1, 0.1, color="gray", alpha=0.15); axes[2].axvline(0, color="k", lw=0.8)
axes[2].set_yticks(range(len(names)), names); axes[2].set_xlabel("SMD (fake - real), серая зона |SMD| < 0,1 = баланс")
axes[2].legend(fontsize=8); axes[2].set_title("Баланс: fake крупнее и реже из групповых фото")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Таблица: средние признаков у real и fake и SMD (разница средних в стандартных отклонениях; больше 0,1 по модулю подсвечено = классы заметно различаются). Графики: доля real в каждом сплите с интервалом; сколько лиц на фото; SMD каждого признака (точки вне серой зоны = дисбаланс).*

**Что видим.**

- **Доля real в сплитах разная**: 56,3% в Train, 31,2% в Val, 42,3% в Test-Dev; интервалы не
  пересекаются, связь «сплит ↔ метка» умеренная (V Крамера 0,16). **98% кадров Val содержат ровно 2
  размеченных лица** (в Train 38%, в Test-Dev 47%). При «случайном» делении одной выборки так не бывает:
  сплиты различаются по составу.
- **Баланс real/fake нарушен по контексту, а не только по размеру.** Самые большие |SMD|: «лицо из
  смешанного кадра» (−0,82 / −1,65 / −1,17) и «лиц на кадре» (−0,59 / −0,40 / −0,57): real-лица живут
  в групповых фото, fake часто приходят из кадров с 1–2 лицами. Сторона лица: fake крупнее
  (SMD +0,23 / +0,17 / +0,36; медиана в Train 85 против 73 px). Fake ниже в кадре (SMD по y до +0,39).
  Положение по горизонтали и доля лиц < 32 px сбалансированы (|SMD| < 0,1).

**Что это значит.** Модель может отличать классы по тому, *сколько людей вокруг лица* и *насколько
лицо крупное*, не глядя на подделку. Это два главных кандидата в шорткат по разметке. Размер здесь взят по рамке
разметки. Одинаково ли она обводит real и fake, мы ещё не знаем, это проверит шаг 3.4.

**Решение.** Качество меряем числами, которые не зависят от доли классов (выбор метрики: раздел 9), порог
выбираем на отдельной части Train, Val используем как «тест сдвига». Сравнения real/fake дальше делаем и в целом, и внутри
смешанных кадров. К размеру лица возвращаемся в 7.1, а в части 2 проверяем, сколько можно угадать по одним
этим числам, не видя картинки (15.2).

**Что дальше.** Любое сравнение и любая оценка модели имеют смысл, только если одни и те же фото не лежат и в
обучении, и в проверке. Поэтому сначала ищем копии (шаг 2).
""")

# =====================================================================
# ШАГ 2. ДУБЛИ И УТЕЧКИ
# =====================================================================
md(r"""
---
# 2. Дубли и утечки между сплитами

**Зачем.** Если одно и то же фото есть и в Train, и в Test-Dev, модель его «помнит», и качество на тесте
завышено (утечка). Дубли внутри Train тоже опасны: при кросс-валидации копия попадёт и в обучение, и в
проверку. В Kaggle-версии датасета дублей было 27%, поэтому в оригинале это главный открытый вопрос.

**Как ищем.** Сравнить попиксельно все 2,5 млрд пар кадров долго, поэтому в два этапа:
1. **Кандидаты по dHash.** dHash: 64-битный «отпечаток» картинки: кадр уменьшаем до 9×8 пикселей и для
   каждого пикселя записываем, ярче ли он соседа справа. У похожих картинок похожие отпечатки.
   Похожесть меряем **расстоянием Хэмминга**: числом различающихся битов из 64 (0 = совпадают).
2. **Проверка пикселями.** Для каждой пары-кандидата считаем **MAE**: среднюю абсолютную разницу
   яркости пикселей миниатюр 64×64 (шкала 0…255; < 2 = на глаз неотличимы). Считаем её **только по
   фону** (вне рамок лиц обоих кадров): если два кадра сделаны из одного фото, но лица подменены
   по-разному, фон у них совпадёт, а лица нет.
""")

code(r"""
t0 = time.time()
cand = close_pairs(frames["dhash"].to_numpy(np.uint64), max_dist=10)       # мягкий порог: хэш только отбирает
boxes_by_row = [faces_by_frame[k][["x", "y", "w", "h"]].to_numpy(float).tolist() for k in zip(frames["split"], frames["image_id"])]
cand = pixel_check(cand, thumbs, boxes_by_row, list(zip(frames["width"], frames["height"])))
cand["cross_split"] = frames["split"].to_numpy()[cand["i"]] != frames["split"].to_numpy()[cand["j"]]
print(f"Пар-кандидатов (Хэмминг <= 10): {len(cand):,} за {time.time() - t0:.0f} c")

fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
bins = np.logspace(-4, 2.3, 80)
for cross, name, col in [(False, "внутри сплита", "#2a78d6"), (True, "между сплитами", "#eb6834")]:
    v = cand.loc[cand["cross_split"] == cross, "mae_bg"].dropna().clip(lower=1e-4)
    axes[0].hist(v, bins=bins, color=col, alpha=0.6, label=f"{name} ({len(v):,} пар)")
axes[0].axvline(2, color="k", ls="--", lw=1)
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].legend()
axes[0].set_xlabel("MAE фона (0..255, лог)"); axes[0].set_ylabel("пар (лог)")
axes[0].set_title("Два горба: «фон тот же» (MAE около 0) и «разные фото»")
dup_share = cand.groupby("hamming")["mae_bg"].apply(lambda s: (s < 2).mean())
axes[1].bar(dup_share.index, dup_share.values, color="#2a78d6")
axes[1].set_xlabel("расстояние Хэмминга dHash, бит"); axes[1].set_ylabel("доля пар-дублей (MAE фона < 2)")
axes[1].set_title("Порог «Хэмминг <= 4» неточен: дубли есть и при 5-7")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Слева: насколько отличается фон у пар-кандидатов (левее = одинаковее; пунктир = порог «копия»). Справа: какая доля кандидатов оказалась копиями при разной похожести отпечатков.*

**Что видим.**

- Кандидатов 46 810 пар. MAE фона распадается на **два горба**: копии (MAE 10⁻⁴…10⁻², фон совпадает
  до шума округления) и разные фото (MAE 10…200). Между 0,1 и 2 почти пусто, поэтому порог 2 выбран по
  провалу распределения.
- Доля копий среди кандидатов: при Хэмминге 0–3 почти 100%, при 4 около 70%, при 5 около 30%, дальше
  почти ноль. Фиксированный порог по хэшу ошибался бы в обе стороны, пиксельная проверка обязательна.
- **Ни одна пара из разных сплитов не имеет MAE фона < 2.**
""")

md(r"""
## 2.1 Копии одного фото: как выглядят и сколько их

Пары с MAE фона < 2 объявляем копиями и собираем в группы (если A копия B, а B копия C, это одна
группа). Номер группы `source_id` это наша оценка «исходного фото Open Images».
""")

code(r"""
dups = cand[cand["mae_bg"] < 2]
frames["source_id"] = groups_from_pairs(len(frames), dups)
frames["group_size"] = frames.groupby("source_id")["split"].transform("size")
n_src = frames["source_id"].nunique()
print(f"Пар-копий: {len(dups):,}, из них между сплитами: {int(dups['cross_split'].sum())}")
print(f"Исходных фото: {n_src:,} (в статье: 45 473); кадров на одно фото: {len(frames) / n_src:.2f}")
print(f"Доля исходных фото, использованных больше одного раза: {(frames.groupby('source_id').size() > 1).mean():.0%}")
print("Доля кадров, у которых есть копия:", frames.groupby("split")["group_size"].apply(lambda s: f"{(s > 1).mean():.1%}").loc[SPLITS].to_dict())

def show_group(src):
    rows = frames[frames["source_id"] == src].head(2)
    imgs = [frame_img(r["split"], r["image_id"]) for _, r in rows.iterrows()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, img, (_, fr) in zip(axes, imgs, rows.iterrows()):
        g = faces_by_frame[(fr["split"], fr["image_id"])]
        ax.imshow(draw_faces(img, g)); ax.axis("off")
        ax.set_title(f"{fr['split']} #{fr['image_id']}: {(g['label'] == 'real').sum()} real, {(g['label'] == 'fake').sum()} fake", fontsize=9)
    axes[2].imshow(np.clip(np.abs(imgs[0].astype(int) - imgs[1].astype(int)).sum(axis=2), 0, 60), cmap="magma")
    axes[2].set_title("разница двух копий: светлое = отличается", fontsize=9); axes[2].axis("off")
    plt.tight_layout(); plt.show()

for src in frames.loc[(frames["group_size"] == 2) & (frames["split"] == "Train"), "source_id"].drop_duplicates().sample(2, random_state=SEED):
    show_group(src)
""")

md(r"""
*Как читать. Числа: сколько найдено копий и исходных фото. Картинки: две копии одного фото и карта их разницы (светлое = отличается).*

**Что видим.**

- 25 021 пара копий, **все внутри сплитов, между сплитами 0**.
- **Исходных фото 45 281**, в статье написано 45 473: совпадение с точностью 0,4%.
- Копия есть у 70–75% кадров; почти все группы из двух кадров. В пересчёте на исходные фото дважды
  использовано чуть больше половины, 55%.
- На картинках две копии совпадают пиксель в пиксель везде, кроме лиц: в одной копии лицо оставили
  настоящим, в другой заменили (или заменили по-разному).

**Что это значит.** Так устроен весь датасет: примерно 45 тыс. исходных фото, и больше половины
использовано **дважды** с разными случайными подменами (1,55 кадра на фото). Авторы держали обе копии
в одном сплите, поэтому тест честный. Но внутри Train у 70% кадров есть «близнец»: если делить Train
на фолды по кадрам, копия окажется и в обучении, и в проверке.

**Решение.** Официальные сплиты оставляем. Любую кросс-валидацию и отложенную часть Train делим по
`source_id` (исходному фото), а не по кадру.
""")

md(r"""
## 2.2 Утечки между сплитами: та же сцена и тот же человек

Точных копий между сплитами нет, но остаются два более тонких вида утечки. Фото в Open Images часто
идут **сериями**: несколько снимков одного селфи подряд или десятки фото одного мероприятия
(банкет, вручение наград, пресс-волл). Соседние снимки серии это разные файлы, но на них те же люди.

- **Та же сцена:** почти тот же кадр, камера чуть сдвинулась. Ищем среди пар кадров с MAE фона от 2 до 8
  (выше порога копий, но намного ниже «разных фото»).
- **Тот же человек на другом снимке события:** целые кадры разные, но кроп лица почти тот же. Ищем,
  сравнивая dHash **кропов лиц** между сплитами и проверяя кандидатов по MAE миниатюр 32×32.
""")

code(r"""
# Уровень 1: та же сцена (кадры)
scene_pairs = cand[(cand["mae_bg"] < 8) & (cand["hamming"] <= 5)]
frames["scene_id"] = groups_from_pairs(len(frames), scene_pairs)
frames["scene_n_splits"] = frames.groupby("scene_id")["split"].transform("nunique")

# Уровень 2: тот же человек (кропы лиц): Train против Val + Test-Dev, Val против Test-Dev
fh = faces["face_dhash"].to_numpy(np.uint64)
def cross_face_pairs(split_a, splits_b, max_dist=6, chunk=500):
    ia, ib = np.where(faces["split"] == split_a)[0], np.where(faces["split"].isin(splits_b))[0]
    out = []
    for s in range(0, len(ia), chunk):
        d = np.bitwise_count(fh[ia[s:s + chunk], None] ^ fh[None, ib])
        r, c = np.nonzero(d <= max_dist)
        out.append(pd.DataFrame({"a": ia[s + r], "b": ib[c]}))
    return pd.concat(out, ignore_index=True)
xf = pd.concat([cross_face_pairs("Train", ["Val", "Test-Dev"]), cross_face_pairs("Val", ["Test-Dev"])], ignore_index=True)
xf["mae_crop"] = np.abs(face_thumbs[xf["a"]].astype(np.int16) - face_thumbs[xf["b"]].astype(np.int16)).mean(axis=(1, 2))
print("MAE кропов у кандидатов-лиц из разных сплитов:")
print(pd.cut(xf["mae_crop"], [0, 6, 8, 10, 12, 15, 20, 255]).value_counts().sort_index().to_string())

same_person = xf[xf["mae_crop"] < 10]
faces["leak_person"] = faces.index.isin(np.r_[same_person["a"], same_person["b"]])
leak_frames = faces.loc[faces["leak_person"], ["split", "image_id"]].drop_duplicates()
frames["leak_person"] = pd.MultiIndex.from_frame(frames[["split", "image_id"]]).isin(pd.MultiIndex.from_frame(leak_frames))
frames["leak_any"] = (frames["scene_n_splits"] > 1) | frames["leak_person"]
summary = pd.DataFrame({
    "кадров со сценой в другом сплите": frames.groupby("split")["scene_n_splits"].apply(lambda s: (s > 1).sum()),
    "кадров с тем же человеком в другом сплите": frames.groupby("split")["leak_person"].sum(),
    "кадров с любой утечкой": frames.groupby("split")["leak_any"].sum(),
    "кадров всего": frames.groupby("split").size()}).loc[SPLITS].astype(int)
summary["доля кадров с утечкой"] = summary["кадров с любой утечкой"] / summary["кадров всего"]
summary.style.format({"доля кадров с утечкой": "{:.2%}"})
""")

code(r"""
# Примеры: верхний ряд - та же сцена (серия снимков), нижние - тот же человек на другом снимке события
ex_scene = cand[(cand["cross_split"]) & (cand["mae_bg"].between(2, 8))].sort_values("mae_bg").head(1)
ex_person = same_person.sort_values("mae_crop").iloc[[0, len(same_person) // 2]]
fig, axes = plt.subplots(3, 2, figsize=(11, 10))
for k, (_, pr) in enumerate(ex_scene.iterrows()):
    for ax, idx in zip(axes[0], [pr["i"], pr["j"]]):
        fr = frames.iloc[int(idx)]
        ax.imshow(draw_faces(frame_img(fr["split"], fr["image_id"]), faces_by_frame[(fr["split"], fr["image_id"])], masks=False))
        ax.set_title(f"та же сцена: {fr['split']} #{fr['image_id']}", fontsize=9); ax.axis("off")
for row_axes, (_, pr) in zip(axes[1:], ex_person.iterrows()):
    for ax, idx in zip(row_axes, [pr["a"], pr["b"]]):
        r = faces.iloc[int(idx)]
        vis = draw_faces(frame_img(r["split"], r["image_id"]), faces_by_frame[(r["split"], r["image_id"])], masks=False)
        t = max(3, int(max(vis.shape[:2]) / 250))
        cv2.rectangle(vis, (int(r["x"]) - 2 * t, int(r["y"]) - 2 * t), (int(r["x"] + r["w"]) + 2 * t, int(r["y"] + r["h"]) + 2 * t), (255, 220, 0), t)
        ax.imshow(vis); ax.axis("off")
        ax.set_title(f"тот же человек (жёлтая рамка): {r['split']} #{r['image_id']}, MAE кропа {pr['mae_crop']:.1f}", fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Список: насколько похожи кропы лиц-кандидатов из разных сплитов (меньше = похожее). Таблица: сколько фото в каждом сплите имеют «ту же сцену» или «того же человека» в другом сплите. Картинки: примеры.*

**Что видим.**

- **Та же сцена** (серийные снимки, MAE фона 2–8): по 5 кадров в каждом сплите. На примере это селфи,
  снятое серией: два кадра попали в Val и Test-Dev.
- **Тот же человек на другом снимке события**: у пар лиц из разных сплитов MAE кропов распадается
  так же: ниже 10 это один и тот же человек (47 пар), от 12 уже разные люди. На примерах это выпускной
  и вручение награды: соседние фото одной серии попали в Train и Test-Dev.
- Всего кадров с утечкой: Train 27 (0,06%), Val 9 (0,12%), Test-Dev 23 (0,12%).

**Что это значит.** Утечка есть, но это утечка **личности** (те же люди с соседнего снимка), а не
картинки, и она в 4–8 раз ниже порога 0,5%, при котором стоило бы перестраивать сплиты. Это нижняя
оценка: dHash кропа находит человека только в почти той же позе.

**Решение.** Сплиты не меняем. Флаг `leak_any` остаётся справочным: таких кадров слишком мало, чтобы заметно
сдвинуть оценку, поэтому из проверки мы их не убирали. Того же человека в другой позе мы не искали, это
ограничение анализа.
""")

md(r"""
## 2.3 Одно лицо в двух копиях фото

В двух копиях одного фото на одном и том же месте кадра стоит одно и то же лицо. Его метка в копиях
может совпадать или различаться, и это даёт три случая:

| Случай | Что произошло | Чем это полезно или опасно |
| --- | --- | --- |
| real в обеих копиях | лицо не трогали ни разу: **одинаковые пиксели** попали в датасет дважды | настоящих лиц «по факту» меньше, чем строк в таблице |
| real в одной, fake в другой | в одной копии лицо оставили, в другой заменили | готовая пара «оригинал и подделка» с одинаковым фоном и светом |
| fake в обеих копиях | одно исходное лицо заменили дважды разными «людьми» | две разные подделки одного места |

Лица копий сопоставляем по совпадению рамок (IoU ≥ 0,5: площадь пересечения ÷ площадь объединения).
""")

code(r"""
faces = faces.merge(frames[["split", "image_id", "source_id", "group_size", "scene_id", "scene_n_splits"]], on=["split", "image_id"])
parent = np.arange(len(faces))   # объединяем совпавшие лица в группы «одно исходное лицо»
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a
pairs = []
for _, g in faces[faces["group_size"] > 1].groupby("source_id"):
    idx, b, img = g.index.to_numpy(), g[["x", "y", "w", "h"]].to_numpy(float), list(zip(g["split"], g["image_id"]))
    for a in range(len(idx)):
        for c in range(a + 1, len(idx)):
            if img[a] != img[c] and iou(b[a], b[c]) >= 0.5:
                pairs.append((idx[a], idx[c])); parent[find(idx[a])] = find(idx[c])
faces["face_src_id"] = [find(i) for i in range(len(faces))]
fp = pd.DataFrame(pairs, columns=["a", "b"])
fp["случай"] = [" + ".join(sorted([faces.at[a, "label"], faces.at[b, "label"]])) for a, b in zip(fp["a"], fp["b"])]
fp["MAE кропов"] = np.abs(face_thumbs[fp["a"]].astype(np.int16) - face_thumbs[fp["b"]].astype(np.int16)).mean(axis=(1, 2))
display(fp.groupby("случай").agg(пар=("a", "size"), медиана_MAE=("MAE кропов", "median")).style.format({"медиана_MAE": "{:.1f}"}))
n_real_rows = (faces["label"] == "real").sum()
n_real_unique = faces.loc[faces["label"] == "real", "face_src_id"].nunique()
print(f"Строк real: {n_real_rows:,}; уникальных настоящих лиц: {n_real_unique:,} ({n_real_unique / n_real_rows:.0%})")
""")

code(r"""
# Галерея: в каждом ряду одно исходное лицо во всех копиях фото
labels_of = faces.groupby("face_src_id")["label"].agg(set)
mixed_src = labels_of[labels_of.apply(lambda v: v == {"real", "fake"})].index
pick = faces[faces["face_src_id"].isin(mixed_src) & (faces["face_side_px"] >= 80)]["face_src_id"].drop_duplicates().sample(4, random_state=SEED)
fig, axes = plt.subplots(len(pick), 3, figsize=(8, 2.8 * len(pick)))
for row_axes, src in zip(axes, pick):
    g = faces[faces["face_src_id"] == src].sort_values("category_id").head(3)
    box = tuple(g.iloc[0][["x", "y", "w", "h"]])     # одна рамка на все копии, чтобы кропы совпадали
    for ax in row_axes:
        ax.axis("off")
    for ax, (_, r) in zip(row_axes, g.iterrows()):
        ax.imshow(crop_of(r, box=box))
        ax.set_title(f"{r['label'].upper()} ({r['split']} #{r['image_id']})", fontsize=8, color=PLOT_COLOR[r["label"]], fontweight="bold")
fig.suptitle("Одно исходное лицо в разных копиях фото")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Таблица: сколько пар «одно лицо в двух копиях фото» каждого вида и насколько различаются их кропы (0 = пиксель в пиксель). Галерея: одно лицо в разных копиях.*

**Что видим.**

- **real + real: 29 827 пар с MAE 0,0**: одинаковые настоящие лица попали в датасет дважды пиксель в
  пиксель. Из 110 836 строк real уникальных настоящих лиц 81 022 (73%).
- **real + fake: 16 705 пар**: в одной копии лицо настоящее, в другой подменено.
- **fake + fake: 27 704 пары**: одно лицо подменено дважды разными «людьми».
- На галерее подмена сохраняет позу, причёску, свет и фон, но меняет черты лица.

**Что это значит.** (1) Каждое четвёртое real-лицо в таблице повторяет другое. При случайном делении
по кадрам одно и то же настоящее лицо попадёт и в обучение, и в проверку, это прямая утечка.
(2) 16,7 тыс. пар «оригинал и подделка» с идентичным фоном. В паре одинаково всё, кроме самой подмены, поэтому
это лучший материал, чтобы отделить её действие от всего остального.

**Решение.** Группировать по `source_id` (решение из 2.1 закрывает и эту утечку). Пары сохраняем
через `face_src_id` и используем трижды:
- проверяем разметку и нарезку: одинаково ли вырезано одно и то же лицо (3.4, 8.1, 8.2);
- отделяем след генератора от отбора лиц: что меняет сама подмена (4.2, 7.1, 7.5);
- проверяем обученную модель: даёт ли она подделке балл выше, чем оригиналу того же лица (часть 2, 15.3).

## Итог шага 2

| Проверка | Нашли | Решение |
| --- | --- | --- |
| Копии одного фото | 45 281 исходное фото, у 70–75% кадров есть копия; **между сплитами копий нет** | сплиты честные; кросс-валидацию и части Train делить по `source_id` (9.2) |
| Та же сцена / тот же человек в разных сплитах | 59 кадров (0,06–0,12%), нижняя оценка | сплиты не меняем, флаг `leak_any` справочный |
| Одинаковые real-лица в копиях | 27% строк real повторяют другие | группировка по `source_id` |
| Пары «оригинал и подделка» | 16 705 | проверка разметки и нарезки (3.4, 8), следа генератора (7.5) и модели (15.3) |

**Главный открытый вопрос закрыт:** в отличие от Kaggle-версии, в оригинале нет копий одного фото между
сплитами. Дубли есть, но они структурные (две подмены одного фото) и лежат внутри сплитов. Значит, фото в
проверке новые. Остаётся вопрос, верны ли метки и что именно попадёт в модель (шаг 3).
""")

# =====================================================================
# ШАГ 3. ОБЪЕКТ АНАЛИЗА И НАДЁЖНОСТЬ МЕТОК
# =====================================================================
md(r"""
---
# 3. Что подаём модели и где метка может врать

**Объект анализа: лицо.** Модель получает не всё фото, а **кроп**: квадрат вокруг лица со стороной
1,3 × большая сторона рамки, уменьшенный до 256×256. Так режут лица в FaceForensics++ и DeepfakeBench,
это делает результаты сравнимыми со статьями; запас 30% нужен, чтобы в кроп попал шов вклейки. Пока строим
кроп по рамке разметки. Годится ли она, выяснится в 3.4, а окончательное правило записано в разделе 8.

Дальше разбираем ситуации, где кроп и его метка расходятся с тем, что модель на самом деле видит.
Это самые важные для обучения находки.
""")

code(r"""
r0 = faces[(faces["split"] == "Val") & (faces["image_id"] == 0)].iloc[0]
img = frame_img("Val", 0)
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
for sc, ls in [(1.3, "-"), (2.0, "--")]:
    x0, y0, side = square_box(r0["x"], r0["y"], r0["w"], r0["h"], sc)
    axes[0].add_patch(plt.Rectangle((x0, y0), side, side, fill=False, ec="yellow", lw=1.5, ls=ls))
axes[0].imshow(draw_faces(img, faces_by_frame[("Val", 0)])); axes[0].axis("off")
axes[0].set_title("кадр: квадраты кропов x1,3 (сплошной) и x2,0 (пунктир)")
for ax, sc in zip(axes[1:], [2.0, 1.3, 1.0]):
    ax.imshow(crop_face(img, r0["x"], r0["y"], r0["w"], r0["h"], scale=sc, out=256)); ax.axis("off")
    ax.set_title(f"кроп x{sc}" + (" (вход модели)" if sc == 1.3 else ""))
plt.tight_layout(); plt.show()
""")

md(r"""
## 3.1 Три типа кадров

Каждый кадр по составу размеченных лиц относится к одному из трёх типов:
- **все лица настоящие** (`all_real`): ни одно лицо не подменяли;
- **все лица подменены** (`all_fake`);
- **смешанный** (`mixed`): на фото есть и настоящие, и подменённые лица. В таком кадре real и fake сняты
  одной камерой при одном свете, поэтому их сравнение ближе всего к «чистому» следу подделки.
""")

code(r"""
ft = pd.crosstab(frames["split"], frames["frame_type"], normalize="index").loc[SPLITS, ["all_real", "mixed", "all_fake"]]
ff = pd.crosstab([faces["split"], faces["label"]], faces["frame_type"], normalize="index").loc[SPLITS, ["all_real", "mixed", "all_fake"]]
lpf = faces.groupby(["split", "frame_type"])["n_faces_in_frame"].mean().unstack().loc[SPLITS, ["all_real", "mixed", "all_fake"]]
display(Markdown("**Доля кадров каждого типа**")); display(ft.style.format("{:.1%}"))
display(Markdown("**Откуда берутся лица каждого класса** (доля лиц класса из кадров данного типа)")); display(ff.style.format("{:.1%}"))
display(Markdown("**Среднее число лиц на кадре данного типа**")); display(lpf.style.format("{:.2f}"))
""")

md(r"""
*Как читать. Первая таблица: доля фото каждого типа в сплите. Вторая: из фото какого типа приходят лица каждого класса (строка = 100%). Третья: сколько в среднем лиц на фото такого типа.*

**Что видим.**

- Смешанных кадров большинство (Train 74%, Val 58%, Test-Dev 68%), «все fake» 25–42%, а **кадров «все
  real» почти нет**: 1,0% Train, 0,1% Val, 0,2% Test-Dev.
- 99% real-лиц приходят из смешанных кадров. Fake из кадров «все fake» составляют 28% fake Train, 59%
  fake Val, 42% fake Test-Dev, и в таких кадрах в среднем 2 лица, а в смешанных кадрах Train 6,3.

> **Опасность 1.** Фото, где все лица настоящие, модель почти не видит. Модель на всём кадре выучила бы
> «если на фото есть лица, какое-то подменено».
>
> **Опасность 2.** Real-лица приходят из групповых фото, fake часто из фото на двоих. В кроп ×1,3
> попадают соседи, поэтому «тесный кроп с чужими лицами» сам по себе подсказывает real (подробнее 3.2).

**Решение.** Модель работает с лицами, а не с кадрами. Сравнения real/fake делаем и внутри смешанных
кадров, где фото общее. Насколько число лиц подсказывает метку, меряем в 7.5 и 15.2.
""")

md(r"""
## 3.2 Чужое лицо в кропе

**Что проверяем.** В групповом фото лица стоят тесно, и в квадрат кропа одного лица может попасть
соседнее. Если в кроп **настоящего** лица попадает половина **подменённого** соседа, метка «real» на
этом кропе становится неоднозначной: модель видит артефакт подделки, а ей говорят «настоящее».

**Как считаем.** Для каждого лица строим кроп и смотрим, какая доля рамки каждого соседа в него
попадает. Лицо «загрязнено», если в кроп попадает ≥ 20% рамки соседа. Отдельно считаем соседей
**с противоположной меткой** и любых соседей; для кропа ×1,3 (вход модели) и ×2,0 (больше фона).
Считаем по рамкам, а не по пикселям лица, поэтому это **верхняя оценка**.
""")

code(r"""
def contamination(scale, min_share=0.2):
    # для каждого лица: попадает ли в его кроп >= min_share рамки соседа (любого / с другой меткой)
    any_n, opp_n = np.zeros(len(faces), bool), np.zeros(len(faces), bool)
    for _, g in faces[faces["n_faces_in_frame"] > 1].groupby(["split", "image_id"]):
        b, lab = g[["x", "y", "w", "h"]].to_numpy(float), g["category_id"].to_numpy()
        x0, y0, side = square_box(b[:, 0], b[:, 1], b[:, 2], b[:, 3], scale)
        # пересечение кропа лица i с рамкой лица j (матрица n x n), делённое на площадь рамки j
        iw = np.clip(np.minimum((x0 + side)[:, None], (b[:, 0] + b[:, 2])[None]) - np.maximum(x0[:, None], b[None, :, 0]), 0, None)
        ih = np.clip(np.minimum((y0 + side)[:, None], (b[:, 1] + b[:, 3])[None]) - np.maximum(y0[:, None], b[None, :, 1]), 0, None)
        share = iw * ih / (b[:, 2] * b[:, 3])[None]
        np.fill_diagonal(share, 0)
        hit = share >= min_share
        any_n[g.index], opp_n[g.index] = hit.any(axis=1), (hit & (lab[:, None] != lab[None])).any(axis=1)
    return any_n, opp_n

for sc in [1.3, 2.0]:
    faces[f"neighbor_any_{sc}"], faces[f"neighbor_opposite_{sc}"] = contamination(sc)
cont = faces.groupby(["split", "label"])[["neighbor_opposite_1.3", "neighbor_any_1.3", "neighbor_opposite_2.0", "neighbor_any_2.0"]].mean()
cont.columns = ["x1,3: сосед с другой меткой", "x1,3: любой сосед", "x2,0: сосед с другой меткой", "x2,0: любой сосед"]
cont.loc[SPLITS].style.format("{:.1%}").background_gradient(cmap="Oranges", vmin=0, vmax=0.5)
""")

code(r"""
ex = faces[(faces["label"] == "real") & faces["neighbor_opposite_1.3"] & (faces["face_side_px"] >= 64)].sample(6, random_state=SEED)
fig, axes = plt.subplots(2, 6, figsize=(16, 5.6))
for k, (_, r) in enumerate(ex.iterrows()):
    img = frame_img(r["split"], r["image_id"])
    axes[0, k].imshow(crop_face(img, r["x"], r["y"], r["w"], r["h"], 1.3, 192))
    axes[0, k].set_title(f"вход модели, метка REAL", fontsize=8, color=PLOT_COLOR["real"])
    axes[1, k].imshow(crop_face(draw_faces(img, faces_by_frame[(r["split"], r["image_id"])]), r["x"], r["y"], r["w"], r["h"], 1.3, 192))
    axes[1, k].set_title("тот же кроп с разметкой", fontsize=8)
    axes[0, k].axis("off"); axes[1, k].axis("off")
fig.suptitle("В кроп настоящего лица попадает подменённый сосед (красная рамка снизу)")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Таблица: доля лиц, в кроп которых попадает сосед (с другой меткой или любой) при кропе ×1,3 и ×2,0; оранжевее = больше. Картинки: сверху то, что получит модель, снизу тот же кроп с разметкой.*

**Что видим.**

| Сосед с другой меткой в кропе | Train | Val | Test-Dev |
| --- | --- | --- | --- |
| real, кроп ×1,3 | 3,8% | **21,0%** | **10,8%** |
| fake, кроп ×1,3 | 2,8% | 5,6% | 4,8% |
| real, кроп ×2,0 | 13,8% | **46,5%** | 27,1% |

На примерах в кроп настоящего лица заходит половина подменённого соседа.

**Что это значит.** Загрязнение **асимметрично**: страдают в основном real-кропы, сильнее всего в Val
(каждый пятый). Модель получает метку «real» на картинке, где виден артефакт подделки, и в Val это ещё
и испортит оценку: часть ошибок на real будет реакцией на соседа, а не на само лицо.

**Решение.** В таблице лиц есть флаг `neighbor_opposite_1.3` (True, если в кроп ×1,3 попадает ≥ 20%
рамки соседа с другой меткой) и `neighbor_any_1.3`.
- Обучение: такие кропы убираем (в Train это около 3 200 real и 1 800 fake, ~3%).
- Оценка: в Val и Test-Dev такие кропы тоже не берём, иначе непонятно, на чьё лицо ответила модель.
- Запас вокруг лица не увеличиваем: при кропе ×2,0 в Val загрязнена уже почти половина real. Это одна из
  причин остановиться на ×1,3 (8.3).
""")

md(r"""
## 3.3 Какую часть рамки занимает маска

**Что проверяем.** Рамка это прямоугольник, а маска это точный контур лица. Для fake маска показывает
**область, которую на самом деле нарисовал генератор**; всё, что в рамке вне маски (лоб, волосы, уши,
фон по углам), осталось настоящим. Для real маска это просто контур лица. Считаем
`mask_frac_of_bbox` = площадь маски ÷ площадь рамки (0…1).

**Зачем.** Если у fake маска занимает малую часть рамки, «подделка» в кропе состоит в основном из
настоящих пикселей, и модель должна искать артефакт в маленькой области. Если маски real и fake устроены
по-разному, это различие в разметке, а не в лицах.
""")

code(r"""
faces["mask_frac_of_bbox"] = faces["area"] / (faces["w"] * faces["h"])   # area = число пикселей маски (приложение A2)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.4), sharey=True)
for ax, s in zip(axes, SPLITS):
    for lab in ["real", "fake"]:
        v = faces.loc[(faces["split"] == s) & (faces["label"] == lab), "mask_frac_of_bbox"]
        ax.hist(v, bins=np.linspace(0, 1, 51), density=True, histtype="step", lw=2, color=PLOT_COLOR[lab],
                label=f"{lab}: медиана {v.median():.2f}, p5 {v.quantile(0.05):.2f}")
    ax.set_title(s); ax.set_xlabel("площадь маски / площадь рамки"); ax.legend(fontsize=8)
axes[0].set_ylabel("плотность")
fig.suptitle("Маска занимает около 3/4 рамки у обоих классов; у real длиннее хвост маленьких масок", y=1.03)
plt.tight_layout(); plt.show()

# Как выглядят: типичная маска fake, маленькая маска real и маленькая маска fake (лица >= 80 px)
big = faces[faces["face_side_px"] >= 80]
sel = [("fake, типичная маска", big[(big["label"] == "fake") & big["mask_frac_of_bbox"].between(0.72, 0.76)].sample(3, random_state=SEED)),
       ("real, маска < 0,4 рамки", big[(big["label"] == "real") & (big["mask_frac_of_bbox"] < 0.4)].sample(3, random_state=SEED)),
       ("fake, маска < 0,5 рамки", big[(big["label"] == "fake") & (big["mask_frac_of_bbox"] < 0.5)].sample(3, random_state=SEED))]
fig, axes = plt.subplots(1, 9, figsize=(18, 2.6))
for k, (name, g) in enumerate(sel):
    for m, (_, r) in enumerate(g.iterrows()):
        ax = axes[k * 3 + m]
        vis = draw_faces(frame_img(r["split"], r["image_id"]), faces_by_frame[(r["split"], r["image_id"])].loc[[r.name]], letters=False)
        ax.imshow(crop_face(vis, r["x"], r["y"], r["w"], r["h"], 1.4, 160)); ax.axis("off")
        ax.set_title(f"{name}\nдоля {r['mask_frac_of_bbox']:.2f}", fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Графики: какую часть рамки занимает маска лица у real и fake (правее = маска почти заполняет рамку). Картинки: типичные и маленькие маски.*

**Что видим.**

- Медиана доли маски в рамке у обоих классов **0,75–0,76** во всех сплитах. Но у real длиннее левый
  хвост: 5% real-лиц имеют маску меньше 0,43 рамки в Train (у fake 0,61).
- На примерах: типичная маска fake закрывает лицо от бровей до подбородка без лба, волос и ушей.
  Маленькие маски real часто **рваные**: несколько пятен вместо контура лица (дефект разметки), таких
  real с маской < 0,4 рамки около 4% в Train и 1% в Val и Test-Dev. Маленькие маски fake обычно у лиц,
  частично закрытых волосами или рукой.

**Что это значит.** В кропе ×1,3 площадь квадрата не меньше 1,69 площади рамки, а маска fake около 0,75
рамки. Значит, **генератор нарисовал не больше 44% пикселей fake-кропа**, остальное настоящие пиксели
(лоб, волосы, фон). Модели нужно найти подделку в меньшей половине картинки. Поэтому важно не только какая
в кропе текстура, но и **где** она: одно среднее число на весь кроп разбавлено настоящими пикселями. Отсюда
переход от признаков по формулам к нейросети в части 2 (раздел 11), а в 15.4 смотрим, на лицо ли она смотрит.

**Решение.** Доля маски хранится в таблице лиц как справочный столбец `mask_frac_of_bbox`, модели он не
подаётся. Лица с рваной маской из обучения не убираем: сама картинка у них нормальная. Менее точной у них будет
только светлота, её мы меряем внутри маски (шаг 5).
""")

md(r"""
## 3.4 Рамка fake устроена иначе, чем рамка real

**Что проверяем.** В разметке рамка лица у обоих классов совпадает с границами маски. Но маска fake
описывает **подменённую область**, а маска real описывает **всё лицо**. Если эти области разные, то
рамки и кропы real и fake будут кадрированы по-разному, даже если лица одинаковые. Проверить это можно
на парах из шага 2.3, где одно и то же лицо в одной копии фото real, в другой fake: поза, размер и свет
у такого лица одинаковые по построению, отличаться может только разметка.
""")

code(r"""
pair_src = faces[faces["face_src_id"].isin(mixed_src)]
r = pair_src[pair_src["label"] == "real"].groupby("face_src_id")[["x", "y", "w", "h", "area"]].first()
f = pair_src[pair_src["label"] == "fake"].groupby("face_src_id")[["x", "y", "w", "h", "area"]].first()
both = r.index.intersection(f.index); r, f = r.loc[both], f.loc[both]
geo = pd.DataFrame({"ширина рамки fake / real": f["w"] / r["w"], "высота рамки fake / real": f["h"] / r["h"],
                    "сторона рамки (корень из площади) fake / real": np.sqrt(f["w"] * f["h"] / (r["w"] * r["h"])),
                    "площадь маски fake / real": f["area"] / r["area"],
                    "сдвиг верха рамки, доля высоты": (f["y"] - r["y"]) / r["h"],
                    "сдвиг низа рамки, доля высоты": ((f["y"] + f["h"]) - (r["y"] + r["h"])) / r["h"]})
print(f"Пар «одно лицо: real и fake»: {len(both):,}")
display(geo.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T[["10%", "25%", "50%", "75%", "90%"]].style.format("{:.3f}"))
print(f"Доля пар, где рамка fake меньше по площади: {((f['w'] * f['h']) < (r['w'] * r['h'])).mean():.1%}")
""")

code(r"""
# Одно и то же лицо (пиксели real-копии): зелёный контур = маска real, красный = маска fake из другой копии
pick = both.to_series().sample(5, random_state=SEED + 5)
fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
for ax, src in zip(axes, pick):
    g = pair_src[pair_src["face_src_id"] == src]
    rr, ff = g[g["label"] == "real"].iloc[0], g[g["label"] == "fake"].iloc[0]
    img = frame_img(rr["split"], rr["image_id"]).copy()
    H, W = img.shape[:2]
    t = max(2, int(rr["face_side_px"] / 60))
    for row, col in [(rr, (0, 220, 0)), (ff, (255, 40, 40))]:
        cnts, _ = cv2.findContours(polygon_mask(row["segmentation"], H, W), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, col, t)
        cv2.rectangle(img, (int(row["x"]), int(row["y"])), (int(row["x"] + row["w"]), int(row["y"] + row["h"])), col, max(1, t // 2))
    ax.imshow(crop_face(img, rr["x"], rr["y"], rr["w"], rr["h"], 1.5, 224)); ax.axis("off")
    ax.set_title(f"площадь маски fake / real = {ff['area'] / rr['area']:.2f}", fontsize=9)
fig.suptitle("Одно лицо: маска и рамка real (зелёные) и fake (красные). Маска fake не берёт лоб и линию волос")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Таблица: во сколько раз рамка и маска подделки отличаются от рамки того же лица в настоящей копии (1 = одинаково) и насколько сдвинуты верх и низ рамки; столбцы = 10%, 25%, 50%, 75%, 90% пар. Картинки: зелёный контур = разметка real, красный = разметка fake того же лица.*

**Что видим.**

- На 16 669 парах «одно лицо, real и fake» **рамка fake меньше рамки real в 95% пар**. Медианы:
  ширина 0,94, высота 0,90, сторона 0,91, площадь маски 0,87 от real. Верх рамки fake ниже на 6% высоты лица (у четверти
  пар на 16% и больше), низ почти совпадает.
- На картинках видно почему: маска real обводит всё лицо до линии волос, маска fake только область,
  которую нарисовал генератор, без лба. Рамка у обоих классов = границы маски.

> **Опасность 3 (шорткат из разметки).** Кроп, построенный по рамке из разметки, у fake **кадрирован
> иначе**: лицо крупнее, лба и волос меньше, центр ниже. Модель может научиться отличать классы по
> кадрированию, а не по подделке.

**Что это значит для других выводов.** Рамка разметки плохая линейка для размера лица: у fake сторона занижена
примерно на 9%. Значит, сравнение размеров из шага 1.5 **преуменьшает** разницу между классами. В 7.1 меряем
размер заново, по рамке независимого детектора.

**Решение.** Кропы строим **не по рамке из разметки, а по рамке детектора лиц** (YuNet
находит 97–100% размеченных лиц ≥ 32 px обоих классов, шаг 3.6): процедура одна для real и fake, как в
DeepfakeBench. Рамку из разметки используем только для сопоставления детекции с меткой. Насколько сильна
эта лазейка, меряем в 8.1, а пользуется ли ею нейросеть, в 15.1.
""")

md(r"""
## 3.5 Очень маленькие лица

**Что проверяем.** Сколько в данных лиц, на которых подделку **физически нельзя увидеть**. Возьмём
лицо 20×20 пикселей: в кроп 256×256 его придётся растянуть в 13 раз, каждый исходный пиксель станет
пятном 13×13. Мелкие следы генератора (текстура кожи, шов) при этом исчезают.

**Откуда порог 32 px.** Это не закон, а принятая граница «маленького объекта»: в стандарте COCO
маленькими считаются объекты меньше 32×32 пикселей, и детекторы на них работают заметно хуже. Мы
проверяем, разумен ли этот порог для наших данных, тремя способами: глазами, по доле таких лиц и по
тому, видит ли их независимый детектор лиц (3.6).

Размер лица `face_side_px` = √(ширина × высота рамки).
""")

code(r"""
sb = pd.crosstab([faces["split"], faces["label"]], faces["size_bin"], normalize="index").loc[SPLITS]
fig, ax = plt.subplots(figsize=(13, 3.6))
colors = ["#7f0000", "#d7301f", "#fdbb84", "#9ecae1", "#3182bd"]
labels = [f"{s} {l}" for s, l in sb.index]
left = np.zeros(len(sb))
for c, col in zip(SIZE_NAMES, colors):
    ax.barh(labels, sb[c], left=left, color=col, label=f"{c} px", edgecolor="white")
    for y, (l, v) in enumerate(zip(left, sb[c])):
        if v > 0.04:
            ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if c in ("<32", "32-64", ">=256") else "black")
    left += sb[c].to_numpy()
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("доля лиц"); ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_title("Размер лиц: в Train лица мелкие и fake крупнее real; в Val и Test-Dev лица крупные", pad=28)
plt.tight_layout(); plt.show()
n_tiny = faces[faces["face_side_px"] < 32].groupby(["split", "label"]).size().unstack().loc[SPLITS]
print("Лиц < 32 px:", n_tiny.to_dict("index"))
""")

code(r"""
small = pd.concat([faces[(faces["face_side_px"] < 32) & (faces["label"] == lab)].sample(4, random_state=SEED) for lab in ["real", "fake"]])
fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
for k, (_, r) in enumerate(small.iterrows()):
    img = frame_img(r["split"], r["image_id"])
    x0, y0, side = square_box(r["x"], r["y"], r["w"], r["h"], 1.3)
    axes[0, k].imshow(img[max(int(y0), 0):int(y0 + side), max(int(x0), 0):int(x0 + side)], interpolation="nearest")
    axes[0, k].set_title(f"{r['label'].upper()}, {r['face_side_px']:.0f} px", fontsize=8, color=PLOT_COLOR[r["label"]], fontweight="bold")
    axes[1, k].imshow(crop_face(img, r["x"], r["y"], r["w"], r["h"], 1.3, 256)); axes[1, k].set_title("вход модели 256x256", fontsize=8)
    axes[0, k].axis("off"); axes[1, k].axis("off")
fig.suptitle("Лица меньше 32 px: сверху исходные пиксели, снизу то, что получит модель")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Полосы: доля лиц каждого размера в каждом сплите и классе. Картинки: сверху исходные пиксели маленького лица, снизу то, что получит модель после растяжения.*

**Что видим.**

| Доля лиц | < 32 px | 32–64 | 64–128 | 128–256 | ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| Train real | 3,4% | **35,7%** | 49,7% | 10,8% | 0,3% |
| Train fake | 4,8% | 26,5% | 48,7% | **18,5%** | 1,4% |
| Val real / fake | 0,6% / 0,3% | 6,5% / 1,7% | 10,1% / 6,1% | 61,5% / 71,9% | 21,3% / 20,0% |
| Test-Dev real / fake | 0,6% / 0,3% | 5,0% / 3,6% | 44,3% / 29,6% | 43,2% / 52,8% | 6,9% / 13,7% |

Лиц меньше 32 px: в Train 6 030 (2 897 real и 3 133 fake), в Val 57, в Test-Dev 221.
На картинках real и fake < 32 px выглядят одинаково размытыми пятнами.

**Что это значит.**
1. В Train **лица маленькие** (медиана ~80 px) и fake смещены в сторону крупных, в Val и Test-Dev лица
   в 1,8–2,6 раза крупнее. Модель, обученная на Train, на Val и Test-Dev попадёт в непривычный масштаб.
2. На лицах < 32 px подделку физически не видно, но классы различаются **другим**: детектор лиц находит в
   Train 78% мелких fake и только 53% мелких real (3.6), MediaPipe не находит лицо у 61% мелких real и 41% мелких
   fake (шаг 6.1). Похоже, генератор рисует чёткое лицо даже в 20 px, а мелкие настоящие лица
   размыты и повёрнуты. Модель на таких лицах выучит «чёткость пятна», а не подделку.
3. Проверить качество на мелких лицах всё равно нельзя: в Val и Test-Dev их меньше 1%.

**Решение.** Лица < 32 px исключаем из обучения и оценки и помечаем «недостаточно данных» (в сервисе
это отдельный ответ). Лица 32–64 px оставляем. Качество модели показываем отдельно по группам размера (14.4).
""")

md(r"""
## 3.6 Неразмеченные лица

**Что проверяем.** На некоторых кадрах есть лица без рамки: ни real, ни fake. Ищем их систематически:
запускаем на полных кадрах независимый детектор лиц **YuNet**¹ и берём уверенные находки (уверенность
≥ 0,9, размер ≥ 32 px), которые почти не пересекаются с рамками разметки (покрыто < 30% находки).
Заодно смотрим обратное: находит ли YuNet размеченные лица, и одинаково ли хорошо для real и fake.

¹ *YuNet: лёгкая нейросеть-детектор лиц из библиотеки OpenCV; возвращает рамку, 5 точек лица и уверенность 0…1.*
""")

code(r"""
det["side"] = np.sqrt(det["det_w"] * det["det_h"])
un = det[(det["covered"] < 0.3) & (det["det_score"] >= 0.9) & (det["side"] >= 32)]
t = pd.DataFrame({"кадров": frames.groupby("split").size(),
                  "кадров с неразмеченным лицом": un.groupby("split")["image_id"].nunique(),
                  "неразмеченных лиц": un.groupby("split").size(),
                  "размеченных лиц": faces.groupby("split").size()}).loc[SPLITS]
t["доля кадров"] = t["кадров с неразмеченным лицом"] / t["кадров"]
display(t.style.format({"доля кадров": "{:.1%}"}, precision=0))
print("Медиана размера: неразмеченные", round(un["side"].median()), "px, размеченные", round(faces["face_side_px"].median()), "px")

pick = un.sort_values("det_score", ascending=False).groupby(["split", "image_id"]).head(1).sample(4, random_state=SEED)
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (_, r) in zip(axes, pick.iterrows()):
    vis = draw_faces(frame_img(r["split"], r["image_id"]), faces_by_frame[(r["split"], r["image_id"])], masks=False)
    t_ = max(3, int(max(vis.shape[:2]) / 250))
    for _, q in un[(un["split"] == r["split"]) & (un["image_id"] == r["image_id"])].iterrows():
        cv2.rectangle(vis, (int(q["det_x"]), int(q["det_y"])), (int(q["det_x"] + q["det_w"]), int(q["det_y"] + q["det_h"])), (255, 220, 0), t_)
    ax.imshow(vis); ax.axis("off")
fig.suptitle("Жёлтые рамки: лица, найденные YuNet, которых нет в разметке")
plt.tight_layout(); plt.show()
""")

code(r"""
# Обратная проверка: доля РАЗМЕЧЕННЫХ лиц, которые находит YuNet (IoU с находкой >= 0,3), по размеру и классу
det_by_frame = {k: g[["det_x", "det_y", "det_w", "det_h"]].to_numpy(float) for k, g in det[det["det_score"] >= 0.6].groupby(["split", "image_id"])}
def best_iou(r):
    boxes = det_by_frame.get((r.split, r.image_id), [])
    return max([iou((r.x, r.y, r.w, r.h), b) for b in boxes], default=0.0)
faces["yunet_found"] = [best_iou(r) >= 0.3 for r in faces[["split", "image_id", "x", "y", "w", "h"]].itertuples(index=False)]
rec = faces.groupby(["size_bin", "split", "label"], observed=True)["yunet_found"].mean().unstack()
rec.style.format("{:.0%}")
""")

md(r"""
*Как читать. Первая таблица: сколько найдено неразмеченных лиц. Картинки: жёлтые рамки = лица, которых нет в разметке. Последняя таблица: какую долю размеченных лиц находит детектор, по размеру и классу.*

**Что видим.**

- Уверенно найденное неразмеченное лицо есть в **22,5% кадров Train** (16 045 лиц, это 11% от
  размеченных), в 8,4% кадров Val и 10,4% Test-Dev. Неразмеченные лица мельче (медиана 60 px против 94).
- На картинках это в основном настоящие лица людей на заднем плане, детей, частично закрытые лица.
  Бывают и ошибки детектора (портреты, отражения), поэтому числа это верхняя оценка.
- Размеченные лица ≥ 32 px YuNet находит в 97–100% случаев у обоих классов: детектор «видит» real и fake
  одинаково хорошо. Различие только у лиц < 32 px (3.5).

**Что это значит.** Разметка покрывает не все лица. Похоже, авторы размечали только лица, прошедшие
фильтр пригодности: и подменённые, и оставленные настоящими. Это **хорошо** для сравнения классов
(real и fake прошли один фильтр) и **плохо** для всего остального: неразмеченное лицо может попасть в
кроп соседа, а задачу «найти подделку на всём фото» на этой разметке ставить нельзя.

**Решение.** Работаем только с размеченными лицами. Неразмеченные лица в кропе соседа считаем
настоящим контекстом. Флаг `yunet_found` сохраняем: он нужен для кропов по детектору (3.4).
""")

md(r"""
## 3.7 Одно лицо размечено дважды, иногда с разными метками

**Что проверяем.** Ищем пары рамок одного кадра, которые описывают одно и то же лицо. Рамки двух людей,
стоящих друг за другом, тоже сильно перекрываются, поэтому решение принимаем по **маскам**: если
контуры почти совпадают (IoU масок ≥ 0,6), это одно лицо, размеченное дважды.
""")

code(r"""
def mask_iou(seg_a, seg_b, box_a, box_b):
    # растеризуем обе маски в общем окне вокруг двух рамок и считаем IoU
    x0, y0 = int(min(box_a[0], box_b[0])) - 2, int(min(box_a[1], box_b[1])) - 2
    x1, y1 = int(max(box_a[0] + box_a[2], box_b[0] + box_b[2])) + 2, int(max(box_a[1] + box_a[3], box_b[1] + box_b[3])) + 2
    shift = lambda seg: [(np.array(p, float).reshape(-1, 2) - [x0, y0]).ravel().tolist() for p in seg]
    ma, mb = polygon_mask(shift(seg_a), y1 - y0, x1 - x0).astype(bool), polygon_mask(shift(seg_b), y1 - y0, x1 - x0).astype(bool)
    return (ma & mb).sum() / max((ma | mb).sum(), 1)

ov = []
for (s, img_id), g in faces[faces["n_faces_in_frame"] > 1].groupby(["split", "image_id"]):
    b = g[["x", "y", "w", "h"]].to_numpy(float)
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            if iou(b[i], b[j]) > 0.3:
                ov.append({"ia": g.index[i], "ib": g.index[j], "split": s, "image_id": img_id,
                           "mask_iou": mask_iou(g["segmentation"].iloc[i], g["segmentation"].iloc[j], b[i], b[j]),
                           "метки": " + ".join(sorted([g["label"].iloc[i], g["label"].iloc[j]]))})
ov = pd.DataFrame(ov)
same_face = ov[ov["mask_iou"] >= 0.6]
confl = same_face[same_face["метки"] == "fake + real"]
faces["ann_conflict"] = faces.index.isin(np.r_[confl["ia"], confl["ib"]])
faces["ann_double"] = faces.index.isin(np.r_[same_face["ia"], same_face["ib"]]) & ~faces["ann_conflict"]
display(pd.crosstab(pd.cut(ov["mask_iou"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True), ov["метки"]))
print(f"Противоречивых пар (одно лицо: real и fake): {len(confl)}, лиц {int(faces['ann_conflict'].sum())} "
      f"(по сплитам {faces[faces['ann_conflict']].groupby('split').size().to_dict()}); "
      f"дважды с одной меткой: {int(faces['ann_double'].sum())} лиц; кадров всего: {same_face[['split', 'image_id']].drop_duplicates().shape[0]}")

pick = confl.drop_duplicates(["split", "image_id"]).sample(3, random_state=SEED)
fig, axes = plt.subplots(len(pick), 3, figsize=(12, 3.5 * len(pick)), gridspec_kw={"width_ratios": [1.8, 1, 1]})
for row_axes, (_, pr) in zip(axes, pick.iterrows()):
    img = frame_img(pr["split"], pr["image_id"])
    row_axes[0].imshow(draw_faces(img, faces_by_frame[(pr["split"], pr["image_id"])], masks=False))
    row_axes[0].set_title(f"{pr['split']} #{pr['image_id']}, IoU масок {pr['mask_iou']:.2f}", fontsize=9)
    for ax, idx in zip(row_axes[1:], [pr["ia"], pr["ib"]]):
        r = faces.loc[idx]
        ax.imshow(crop_face(draw_faces(img, faces.loc[[idx]], letters=False), r["x"], r["y"], r["w"], r["h"], 1.6, 224))
        ax.set_title(r["label"].upper(), fontsize=10, color=PLOT_COLOR[r["label"]], fontweight="bold")
    for ax in row_axes:
        ax.axis("off")
fig.suptitle("Одно и то же лицо размечено и как real, и как fake")
plt.tight_layout(); plt.show()
""")

md(r"""
*Как читать. Таблица: пары сильно перекрытых рамок одного фото по тому, насколько совпадают их маски (столбцы = сочетание меток). Картинки: одно лицо, размеченное и real, и fake.*

**Что видим.**

- **73 пары** (146 лиц: Train 106, Val 20, Test-Dev 20), где **одно и то же лицо размечено и real,
  и fake**, и 266 лиц, размеченных дважды с одной меткой. Всего 187 кадров (0,27%).
- На примерах обе рамки лежат на одном лице. Похоже, в разметку кадра попали аннотации и исходного
  фото, и его подменённой копии.

**Что это значит.** Модель получает на один и тот же вход противоположные ответы. Случаев мало, но это
прямой шум в метках. Порог 0,6 по маскам выбран по таблице и примерам, а часть масок рваная, поэтому
73 пары это скорее нижняя оценка.

**Решение.** Флаги `ann_conflict` и `ann_double`. Из обучения и оценки исключаем и противоречивые лица, и
размеченные дважды с одной меткой: вторых всего 266, проще убрать их целиком, чем выбирать одну рамку из двух.

## Итог шага 3

| Находка | Насколько велика | Решение для обучения |
| --- | --- | --- |
| Кадров «все real» почти нет | 0,1–1% кадров | модель на лицах, не на кадрах |
| Чужое лицо с другой меткой в кропе | real: 4% Train, 21% Val, 11% Test-Dev | убрать из обучения и проверки; запас вокруг лица не больше ×1,3 |
| Генератор нарисовал ≤ 44% пикселей fake-кропа | маска ≈ 0,75 рамки | модели нужно видеть, где какая текстура (11, 15.4) |
| **Рамка fake туже рамки real того же лица** | в 95% пар, сторона −9%, верх ниже | **кропы строить по детектору лиц**, а не по разметке; размер лица мерить тоже по детектору |
| Лица < 32 px неинформативны, но классы различаются по «чёткости» | 4% Train, < 1% Val/Test-Dev | исключить, ответ «недостаточно данных» |
| Неразмеченные лица | 22,5% кадров Train | только размеченные лица; ограничение данных |
| Одно лицо с метками real и fake | 73 пары | исключить |

**Что дальше.** Мы знаем, каким лицам можно верить. Теперь посмотрим на сами подделки (шаг 4): без этого
непонятно, какие числа о лице стоит считать.
""")
