# Детекторы подмены лица: как запустить, дообучить и где разместить сервис

Дата проверки: 29 ноября 2026 года. Веса и датасеты не скачивались: читались только README, код, карточки моделей и страницы цен.

Пометки у фактов:
- **[О]** открыл страницу или файл сам и прочитал
- **[С]** видел только в сниппете поиска или в пересказе страницы
- **[П]** по памяти или моя оценка (расчёт)

Важная оговорка: ни одна модель здесь не запускалась. Все выводы «заработает на Mac» сделаны по чтению кода.

---

## Коротко: главное за 1 минуту

1. **Самый простой и сильный старт: GenD.** Три готовые модели на Hugging Face, лицензия MIT, запуск в 10 строк, в коде нет жёсткого `.cuda()`. [О] https://github.com/yermandy/GenD
2. **В репозитории GenD уже лежат обёртки для Effort, Forensics Adapter и FS-VFM** (`src/model/Effort.py`, `ForAda.py`, `FSFM.py`). Через них чужие модели можно запускать без их «родного» кода с CUDA. [О] https://github.com/yermandy/GenD/tree/main/src/model
3. **Кроп лица решает всё.** GenD ждёт лицо, найденное RetinaFace, выровненное по 5 точкам, с запасом 1.3. Effort ждёт лицо от dlib (81 точка), выровненное, запас 1.3, размер 224. Это разные кропы.
4. **Все сильные открытые модели обучены на FF++ (подмена и перенос мимики).** Полный синтез лица покрывают другие веса: DF40 CLIP, FS-VFM для DiFF, Community Forensics.
5. **Дообучение ViT-L на Mac: 20 тыс. кропов × 10 эпох идёт 9-15 часов, 100 тыс. идёт 2-3 суток.** ViT-B в 4-5 раз быстрее.
6. **Hugging Face изменил правила:** чтобы создать Docker Space, теперь нужен платный PRO (9 долларов в месяц). Бесплатно остались только 2 Gradio Space на ZeroGPU. [О] https://huggingface.co/docs/hub/spaces-overview

---

# ЧАСТЬ 1. Модели по одной

## 1.1 GenD (WACV 2026): три варианта

Источники: [О] https://github.com/yermandy/GenD , [О] https://arxiv.org/html/2508.06248 , [О] https://huggingface.co/yermandy/GenD_CLIP_L_14

### (a) Запуск на одном фото

Пример из README [О]:

```python
import requests
import torch
from PIL import Image

from src.hf.modeling_gend import GenD

# - yermandy/GenD_CLIP_L_14
# - yermandy/GenD_PE_L
# - yermandy/GenD_DINOv3_L
model = GenD.from_pretrained("yermandy/GenD_CLIP_L_14")

images = [Image.open(requests.get(url, stream=True).raw) for url in urls]
tensors = torch.stack([model.feature_extractor.preprocess(img) for img in images])
logits = model(tensors)
probs = logits.softmax(dim=-1)
```

- Класс 0 = настоящее, класс 1 = подделка (в коде датасета: `label2name = {0: "real", 1: "fake"}`). [О] https://github.com/yermandy/GenD/blob/main/src/dataset/dataset.py
- Минимальные зависимости из README: `torch==2.8.0 torchvision==0.23.0 transformers==4.56.2`. Для варианта PE ещё нужен `timm`. [О]
- README прямо говорит: модель ждёт **уже вырезанное детектором лицо** («expects that input images are already preprocessed by detector»). [О]
- Жёсткого `.cuda()` в `src/hf/modeling_gend.py` нет. Для Mac достаточно `model.to("mps")` и `tensors.to("mps")`. [О] https://github.com/yermandy/GenD/blob/main/src/hf/modeling_gend.py
- Нужен файл `src/hf/modeling_gend.py`: либо клонировать репозиторий, либо взять тот же файл из репозитория модели на HF (`modeling_gend.py`, 5 КБ). [О]

Подводные камни:
- **Двойная загрузка.** Конструктор сначала качает исходную сеть целиком (`CLIPModel.from_pretrained("openai/clip-vit-large-patch14")`, это весь CLIP вместе с текстовой частью, около 1,7 ГБ [П]), потом поверх кладёт веса GenD (1,2 ГБ). Для облака это долгий холодный старт и лишний пик памяти. [О] код там же
- **Вариант DINOv3 закрыт воротами.** Базовая сеть `facebook/dinov3-vitl16-pretrain-lvd1689m` имеет статус `gated: manual`, файл конфигурации без входа отдаёт код 401. Нужен аккаунт HF и принятие лицензии DINOv3. Вариант PE открыт (`gated: False`, Apache-2.0). [О] https://huggingface.co/api/models/facebook/dinov3-vitl16-pretrain-lvd1689m , https://huggingface.co/api/models/timm/vit_pe_core_large_patch14_336.fb
- В `requirements.txt` для обучения стоит `onnxruntime-gpu==1.21.0`. Для Mac его надо заменить на обычный `onnxruntime` [П]. Сам код детектора лиц умеет работать на CPU: `providers = ["CPUExecutionProvider"]`, если CUDA нет. [О] https://github.com/yermandy/GenD/blob/main/src/retinaface.py

### (b) Препроцессинг, которого ждёт модель

Из статьи, раздел 3.2 [О]:
> 1. Sample 32 frames evenly from each video. 2. Extract the largest face using RetinaFace. 3. Align the face using predicted landmarks. 4. Calculate the bounding box for the aligned face. 5. Enlarge the bounding box by a 1.3× margin. 6. Crop and resize the face to 224×224. 7. Save the image in lossless format.

Команда из README [О]:
```bash
python detector.py -i FaceForensics/.../videos/ -m at_least -n 32 -o datasets/FF/DF/ --det_thres 0.1 -s 1.3 --target_size none
```

Что делает `detector.py` [О] https://github.com/yermandy/GenD/blob/main/detector.py :
```python
dst = np.array([[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]], dtype=np.float32)
...
margin_rate = scale - 1
x_margin = target_size[0] * margin_rate / 2.0
...
M = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)[0]
img = cv2.warpAffine(img, M, target_size, flags=cv2.INTER_LINEAR)
```

Простыми словами:
- **Детектор:** RetinaFace из набора insightface `buffalo_l` (`det_10g.onnx`), запуск через onnxruntime. [О] `src/retinaface.py`
- **Выравнивание: да.** 5 точек (глаза, нос, углы рта) подгоняются к шаблону поворотом, сдвигом и масштабом. Глаза оказываются на высоте 46% кадра.
- **Запас:** `scale = 1.3`.
- **Берётся самое большое лицо.**
- **Размер кропа:** `--target_size none` значит «в родном разрешении», без сжатия. Сохранение в PNG.

Дальше работает препроцессор самой сети [О]:

| Вариант | Размер | Нормализация | Интерполяция | Источник |
|---|---|---|---|---|
| CLIP L/14 | меньшая сторона до 224, потом центр 224×224 | CLIP: mean 0.4815/0.4578/0.4082, std 0.2686/0.2613/0.2758 | bicubic (`resample: 3`) | [О] https://huggingface.co/openai/clip-vit-large-patch14/raw/main/preprocessor_config.json |
| PE-L/14 | 224 (в коде `input_size = (3, 224, 224)`, хотя сеть родом из 336) | mean 0.5, std 0.5 | bicubic, `crop_pct 1.0` | [О] https://huggingface.co/timm/vit_pe_core_large_patch14_336.fb/raw/main/config.json |
| DINOv3 L/16 | 224 | ImageNet [П] | не проверено (конфиг закрыт) | [П] |

Вывод для сервиса: на входе фото → RetinaFace → выравнивание по 5 точкам с запасом 1.3 (функция `align_face` из `detector.py`) → `model.feature_extractor.preprocess`. Функцию `align_face` лучше взять из репозитория как есть.

### (c) Размер

| Вариант | Параметров | Файл весов | Источник |
|---|---|---|---|
| GenD_CLIP_L_14 | 303 968 258 | 1,216 ГБ (`model.safetensors`) | [О] https://huggingface.co/api/models/yermandy/GenD_CLIP_L_14 |
| GenD_PE_L | 316 104 706 | 1,264 ГБ | [О] https://huggingface.co/api/models/yermandy/GenD_PE_L |
| GenD_DINOv3_L | 303 131 650 | 1,213 ГБ | [О] https://huggingface.co/api/models/yermandy/GenD_DINOv3_L |

Память: авторы пишут «120 frames per second on A100 with a batch size of 1, requiring approximately 2GB of VRAM» [О] статья. На Mac процесс инференса займёт около 2-3 ГБ [П].

### (d) На чём обучена

FF++ c23, 3600 видео (720 настоящих), по 32 кадра, около 115 тыс. кадров. Это 4 метода: Deepfakes и FaceSwap (подмена лица), Face2Face и NeuralTextures (перенос мимики). **Полного синтеза лица в обучении нет.** Проверка шла на 14 наборах, тоже видео с подменой и переносом мимики. [О] https://arxiv.org/html/2508.06248

### (e) Лицензия

Код и веса: MIT [О] (`LICENSE` в репозитории, `license: mit` в карточках). Учебный сервис в интернете: можно. Оговорки:
- базовая DINOv3 идёт под своей лицензией `dinov3-license` [О], её условия я не читал;
- модель детектора лиц `buffalo_l` от insightface имеет ограничение «только для некоммерческих исследований» [П], для учебного некоммерческого сервиса это подходит;
- сам датасет FF++ выдаётся по анкете с условиями [П].

### (f) Как авторы дообучают

Открыты только слои LayerNorm и линейная голова. Место в коде [О] https://github.com/yermandy/GenD/blob/main/src/model/GenD.py :

```python
def _freeze_parameters(self):
    # Freeze feature extractor
    self.feature_extractor.requires_grad_(not self.config.freeze_feature_extractor)

    if len(self.config.unfreeze_layers) > 0:
        for name, param in self.named_parameters():
            if any(layer in name for layer in self.config.unfreeze_layers):
                param.requires_grad = True
```

Какие слои открываются, задано в конфиге опыта [О] `src/exp/wacv_rebuttal.py`:
- CLIP: `unfreeze_layers=["pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm"]`
- PE: `["norm_pre", "norm1", "norm2", "norm"]`
- DINOv3: `["norm1", "norm2", "norm"]`

Сколько это параметров: для CLIP L/14 выходит 50 слоёв LayerNorm × 2048 = 102 400, плюс голова 2050. Всего около 104 тыс., это 0,034% сети [П, мой расчёт]. Авторы пишут «0.03% of the total» [О].

Рецепт из статьи [О]:
- Adam, β1 = 0.9, β2 = 0.999, без weight decay, точность bfloat16;
- шаг: разогрев 1 эпоха от 1e-5 до 3e-4, потом косинус 9 эпох вниз до 1e-5, цикл повторяется; «did not improve after two cycles (or 20 epochs)»;
- батч 128;
- потери: кросс-энтропия + α·alignment + β·uniformity, для CLIP α = 0.1, β = 0.5; перед головой признаки делятся на свою длину (L2);
- аугментации из `src/config.py` [О]: отражение 0.5, поворот ±10°, сдвиг 0.1, масштаб 0.9-1.1, размытие с вероятностью 0.1, яркость и контраст 0.1, JPEG с качеством 40-100.

Парные данные: авторы пишут, что обучение на парах «настоящее видео и подделка из того же видео» важно: «training on paired real-fake data from the same source video is essential» [О]. Технически код пары не требует: в конфиге есть флаг `load_pairs: bool = False` [О].

**Можно ли обучить на своей папке: да.** Формат [О] `src/dataset/dataset.py`:
```
... / <dataset_name> / <source_name> / <video_name> / <frame_name>
- If <source_name> has "real" substring, the label is 0
- Otherwise, the label is 1
```
То есть: `datasets/MY/real/person001/000.png` и `datasets/MY/fake_swap/person001/000.png`. Потом список путей: `find datasets/MY/real/* -type f | sort > config/datasets/MY/real.txt` и новый опыт в `src/exp/` по образцу `example-training`. Запуск: `python run_exp.py <имя опыта>`. [О] README

Что поправить для Mac [О по коду, П по последствиям]:
- `precision` по умолчанию `"bf16-mixed"`. На MPS это может не заработать, тогда поставить `"32-true"` или `"16-mixed"`.
- `devices=[0]`, `num_workers=12` в примерах: поставить `devices="auto"` и 4-8 потоков.
- `batch_size` и `mini_batch_size`: в конфиге это разные вещи («Required batch size to perform one step» и «Mini batch size per device»), то есть накопление градиента встроено. На Mac ставить `mini_batch_size=16`, `batch_size=128`. Но потери alignment и uniformity считаются внутри малого батча, при 16 картинках они слабее [П].
- Lightning сам выберет MPS: в `Trainer(...)` ускоритель не задан жёстко. [О] `run.py`

### Сторонние копии GenD на HF
`Ant-One/GenD_CLIP_L_14_FF` и `HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF` (август 2026): это чужие повторы рецепта GenD с SAM и label smoothing, MIT, запуск через `AutoModel.from_pretrained(..., trust_remote_code=True)`. Заявлено Video AUROC 94.26%. Происхождение и набор для проверки не ясны, брать оригинал надёжнее. [О] https://huggingface.co/Ant-One/GenD_CLIP_L_14_FF

---

## 1.2 Effort (ICML 2025)

Источники: [О] https://github.com/YZY-stack/Effort-AIGI-Detection , [О] https://arxiv.org/html/2411.15633

### (a) Запуск на одном фото

Из README [О]:
```
cd DeepfakeBench/
python3 training/demo.py --detector_config training/config/detector/effort.yaml \
  --weights ./training/weights/{NAME_OF_THE_CKPT}.pth --image {IMAGE_PATH or IMAGE_FOLDER}
```
и примечание: для фото лица добавить `--landmark_model ./preprocessing/shape_predictor_81_face_landmarks.dat`, потому что «our model (trained on face deepfakes) used this face extractor for processing faces».

Что мешает на Mac [О] `DeepfakeBench/training/demo.py`, `detectors/effort_detector.py`:
- устройство: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`. На CPU заработает без правок, для MPS надо поменять одну строку;
- **жёстко прописан локальный путь к CLIP:** `CLIPModel.from_pretrained("../models--openai--clip-vit-large-patch14")`. Заменить на `"openai/clip-vit-large-patch14"`;
- нужен `dlib` (на Mac ставится через cmake и компилятор), `loralib`, `imutils`, `scikit-image`;
- `install.sh` ставит `torch==1.12.0+cu113` и `numpy==1.21.5`: на Mac этот файл не запускать, ставить пакеты вручную;
- веса грузятся с `strict=False` (в коде пометка `# FIXME`). Если ключи не совпадут, ошибки не будет, а модель будет выдавать мусор. Надо самому напечатать список несовпавших ключей;
- при предупреждении о нечитаемом файле используется `sys.stderr`, а `import sys` нет.

**Запасной путь проще:** обёртка в репозитории GenD `src/model/Effort.py` [О]. Там нет dlib и CUDA, веса грузятся с `map_location="cpu"`.

### (b) Препроцессинг

Из `demo.py` [О]:
```python
def img_align_crop(img, landmark=None, outsize=None, scale=1.3, mask=None):
    target_size = [112, 112]
    dst = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
                    [33.5493, 92.3655], [62.7299, 92.2041]], dtype=np.float32)
    if target_size[1] == 112:
        dst[:, 0] += 8.0
    ...
    tform = trans.SimilarityTransform()
    tform.estimate(src, dst)
```
```python
img_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
transform = T.Compose([T.ToTensor(),
    T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
```

Простыми словами:
- **Детектор:** `dlib.get_frontal_face_detector()`, берётся самое большое лицо.
- **Точки:** dlib, модель на 81 точку; из них берут 5 (номера 37, 44, 30, 49, 55).
- **Выравнивание: да**, к шаблону ArcFace 112×112, преобразование подобия.
- **Запас:** `scale=1.3`.
- **Размер:** сразу 224×224. Центральной обрезки нет.
- **Нормализация:** CLIP. **Интерполяция:** билинейная.

Обёртка GenD для Effort использует то же: `T.Resize((224, 224), BILINEAR)` + нормализация CLIP [О].

Главное отличие от GenD: другой детектор (dlib против RetinaFace), другой шаблон выравнивания, сжатие всего кропа до 224 без центральной обрезки.

### (c) Размер

CLIP ViT-L/14, около 304 млн параметров [П]. Файл весов `effort_clip_L14_trainOn_FaceForensic.pth`, 1,1 ГБ, лежит на Google Drive [О, размер со страницы-подтверждения Drive] https://drive.google.com/file/d/1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI/view

### (d) На чём обучена

FF++ c23, 8 кадров на видео при обучении. Подмена лица и перенос мимики. Отдельно выложены веса для обычных картинок (не лиц), обученные на GenImage и Chameleon (SD v1.4): это уже детектор «сгенерировано целиком», но не про лица. [О] README

### (e) Лицензия

В README значок CC BY-NC 4.0, отдельного файла LICENSE в репозитории нет (GitHub API отдаёт `license: null`) [О]. Некоммерческий учебный сервис с указанием авторов: по условиям CC BY-NC можно.

### (f) Дообучение

Место в коде [О] `effort_detector.py`:
```python
# After replacing, set requires_grad for residual components
for param_name, param in model.named_parameters():
    if any(x in param_name for x in ['S_residual', 'U_residual', 'V_residual']):
        param.requires_grad = True
    else:
        param.requires_grad = False
```
и выбор ранга: `apply_svd_residual_to_self_attn(clip_model.vision_model, r=1024-1)`.

- Открыто: остаток ранга 1 в каждом из 4 линейных слоёв внимания (q, k, v, out) в 24 блоках, плюс голова `nn.Linear(1024, 2)`. Это 96 × 2049 + 2050 ≈ 0,2 млн [П, мой расчёт]. В статье: «only needs 0.19M parameters» [О].
- Рецепт из `effort.yaml` [О]: Adam, шаг 2e-4 постоянный, weight decay 5e-4, 10 эпох, батч 32, 8 кадров на видео, разрешение 224. Потери: только кросс-энтропия (ортогональные добавки в выложенном коде закомментированы).
- Аугментации (albumentations) [О]: отражение, яркость и контраст, HueSaturation, сжатие JPEG 40-100, шум, размытие движением, CLAHE, ChannelShuffle, Cutout, гамма, GlassBlur.
- **Формат данных:** JSON-файлы DeepfakeBench (видео → метка → список путей кадров) и словарь `label_dict` в `train_config.yaml`. Своя папка real/fake напрямую не подойдёт: надо написать JSON своими руками. [О]
- **На Mac обучающий код не пойдёт без правок:** `torch.cuda.set_device(args.local_rank)` в `train.py`, `data_dict[key].cuda()` в `trainer.py` [О].

Практичный путь: взять класс `SVDResidualLinear` и функцию `apply_svd_residual_to_self_attn` (200 строк) и вставить в свой цикл обучения.

---

## 1.3 Forensics Adapter (CVPR 2025)

Источники: [О] https://github.com/OUC-VAS/ForensicsAdapter , [О] https://arxiv.org/abs/2411.19715

- **(a) Запуск.** Скрипта для одного фото нет. Есть только `python test.py` по наборам DeepfakeBench. В конфиге `device: 'cuda:0'`, в `trainer.py` стоит `DataParallel(self.model, device_ids=[0,1])` и `.cuda()`, CLIP грузится в `download_root='/data/cuixinjie/weights'` [О]. `install.sh` ставит torch 1.12 с CUDA 11.3. Без правок на Mac не пойдёт. **Обходной путь:** обёртка `src/model/ForAda.py` в репозитории GenD [О].
- **(b) Препроцессинг.** Кропы DeepfakeBench (dlib, выравнивание, запас 1.3), `resolution: 256`, нормализация CLIP. Внутри модели вход сжимается до 224: `F.interpolate(images, size=(224, 224), mode='bilinear')` [О] `model/ds.py`. Обёртка GenD делает `cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC)` + нормализация CLIP [О].
- **(c) Размер.** CLIP ViT-L/14 + адаптер на основе `vit_tiny_patch16_224`. Обучаемых 5,7 млн («With only 5.7M trainable parameters») [О]. Файл `ckpt_best.pth`, 918 МБ, Google Drive [О].
- **(d) Данные.** FF++ c23. Подмена и перенос мимики.
- **(e) Лицензия.** CC BY-NC 4.0, в README: «intended for academic research use only» [О].
- **(f) Дообучение.** CLIP заморожен: `if 'clip_model' in name: param.requires_grad = False` [О]. Adam 2e-4, батч 16, 60 эпох, 32 кадра на видео. Потери: `10 * loss1 + 200 * loss_mse + 20 * loss_intra + 10 * loss_clip`. **Нужны маски границы склейки** (`with_mask: true`, `with_xray: true`). На своей папке real/fake без масок обучить нельзя. [О] `config/train.yaml`

---

## 1.4 DFD-HR (CVPR 2026)

Источник: [О] https://github.com/Disguiser15/DFD-HR

- **(a) Запуск.** Скрипта для одного фото нет, только `training/test.py` по наборам. В нём строка `on_2060 = "2060" in torch.cuda.get_device_name()`: без CUDA она падает сразу [О]. В `trainer.py` есть `.cuda()`. `requirements.txt` ставит torch 2.3.1 под cu121. dlib и mmcv не нужны.
- **(b) Препроцессинг.** Кропы DeepfakeBench, **`resolution: 448`**, нормализация CLIP [О] `dfd_hr.yaml`. Внутри картинка 448 режется на 4 плитки по 224 и ещё берётся уменьшенная копия 224: `scales=[0.5, 1], max_split_size=224` [О]. То есть **5 проходов ViT-L на одно фото**.
- **(c) Размер.** CLIP ViT-L/14 заморожен, сверху 48 адаптеров «смесь экспертов» (по 4 эксперта 1024→256→1024), маршрутизаторы, голова `nn.Linear(1536, 2)`. Обучаемых около 100 млн [П, мой расчёт по коду, не проверено запуском]. Файл `ckpt_best.pth.zip`, 1,0 ГБ, Google Drive [О].
- **(d) Данные.** FF++ c23, проверка на DF40 и других. Подмена и перенос мимики.
- **(e) Лицензия.** **Противоречие:** файл LICENSE это Apache-2.0, а значок в README говорит CC BY-NC 4.0 [О]. Безопаснее считать некоммерческой.
- **(f) Дообучение.** CLIP заморожен: `for name, param in model.named_parameters(): param.requires_grad = False` в `get_clip_visual` [О]. Adam 1e-4, батч 16, 20 эпох, 8 кадров на видео. Формат данных: JSON DeepfakeBench. На Mac нереально: 5 проходов ViT-L на картинку и CUDA в коде.

---

## 1.5 FSFM и FS-VFM (CVPR 2025 и расширение 2025 года)

Источники: [О] https://github.com/wolo-wolo/FSFM-CVPR25/tree/FSVFM-extension-R1 , [О] https://huggingface.co/Wolowolo/fsfm-3c , [О] https://arxiv.org/abs/2510.10663

Новость: в том же репозитории HF теперь лежат и веса **FS-VFM ViT-S, ViT-B, ViT-L**, и вариант с лёгким адаптером FS-Adapter. [О]

### (a) Запуск

Из карточки модели [О]:
```python
import models_vit
from huggingface_hub import hf_hub_download
hf_hub_download(local_dir=CKPT_SAVE_PATH, repo_id='Wolowolo/fsfm-3c', filename=CKPT_NAME)
model = models_vit.__dict__['vit_base_patch16'](
    num_classes=2,
    drop_path_rate=0.1,
    global_pool=True,
)
checkpoint = torch.load(os.path.join(CKPT_SAVE_PATH, CKPT_NAME), map_location='cpu')
model.load_state_dict(checkpoint['model'])
```
- Готовый пример для одного фото: `app.py` демо-страницы авторов [О] https://huggingface.co/spaces/Wolowolo/FSFM-deepfake_diffusion_spoof_face_detection . Она сама работает на `cpu-basic`.
- Устройство: `torch.device("cuda" if torch.cuda.is_available() else "cpu")`, на CPU работает [О].
- Зависимости: `timm`, `dlib`. Формат весов `.pth` (pickle): грузить только из доверенного источника.
- **Порядок классов обратный.** Папки `fake` и `real` идут по алфавиту, поэтому класс 0 = подделка, класс 1 = настоящее. В демо: `label = "Deepfake" if prob <= 0.5 else "Real"`; обёртка GenD переставляет выходы: `outputs[..., [1, 0]]` [О].

### (b) Препроцессинг

Из README: «We use DLIB for face detection with a 30% addition cropping size» [О]. Код демо [О]:
```python
def get_boundingbox(face, width, height, minsize=None):
    x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
    size_bb = int(max(x2 - x1, y2 - y1) * 1.3)
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    ...
img = img.resize((224, 224), Image.BICUBIC)
```
- **Детектор:** dlib. **Выравнивания нет.** Квадрат по рамке лица × 1.3.
- **Размер:** 224, бикубическая.
- **Нормализация своя, не ImageNet и не CLIP:** mean `[0.5482, 0.4234, 0.3655]`, std `[0.2789, 0.2439, 0.2349]` (статистика VGGFace2) [О] файл `pretrain_ds_mean_std.txt`. В демо авторы сами пишут, что раньше ошибочно использовали ImageNet и это «may limit performance» [О].
- В обёртке GenD для FS-VFM перебирают приближение `zoom_factor` от 1.0 до 1.5: признак того, что модель чувствительна к запасу вокруг лица [О] `src/exp/third_party.py`.

### (c) Размер (файлы на HF) [О]

| Модель | Файл | Размер |
|---|---|---|
| FSFM ViT-B, FF++ c23 | `finetuned_models/FF++_c23_32frames/checkpoint-min_val_loss.pth` | 1,03 ГБ (в файле лежит и состояние оптимизатора [П]; сама ViT-B это 86 млн параметров, около 0,34 ГБ [П]) |
| FS-VFM ViT-S | `.../ViT-S_VF2_600e/FT_on_FF++_c23_32frames/...` | 0,26 ГБ |
| FS-VFM ViT-B | `.../ViT-B_VF2_600e/...` | 1,03 ГБ |
| FS-VFM ViT-L | `.../ViT-L_VF2_600e/...` | 3,64 ГБ |
| FS-Adapter поверх ViT-L | `finetune_fs-adapter/.../ViT-L_VF2_600e/...` | 1,22 ГБ |

### (d) Данные

Предобучение без меток на VGGFace2 (настоящие лица). Дообучение на FF++ c23 (все 4 метода) для подмены. Есть отдельные веса, дообученные только на FF++ DeepFakes, для проверки на диффузионных лицах (набор DiFF: `_FE`, `_FS`, `_I2I`, `_T2I`). Есть веса против показа экрана и маски (FAS). [О] список файлов HF

### (e) Лицензия

CC BY-NC 4.0 для кода и весов [О]. Некоммерческий учебный сервис: можно с указанием авторов.

### (f) Дообучение

Скрипт авторов для ViT-L, обучается вся сеть [О] `scripts_DFD/run_DfD-ViT-L.sh`:
```
--batch_size 32 --model vit_large_patch16 --epochs 10 --blr 5e-5 --layer_decay 0.90 \
--weight_decay 0.01 --drop_path 0.1 --reprob 0.25 --mixup 0.8 --cutmix 1.0
```
Для ViT-B: `--blr 2.5e-4 --layer_decay 0.65 --weight_decay 0.05`, 10 эпох, батч 32 [О].

Вариант FS-Adapter (сеть заморожена): `--trainable_modules fs-adapter --batch_size 128 --epochs 50 --blr 1e-2 --weight_cl 0.1`. В коде: `if args.trainable_modules == 'fs-adapter': ... param.requires_grad = False` для всего, кроме адаптера [О]. Адаптер для ViT-L это около 0,6 млн параметров [П, расчёт].

**Формат данных самый удобный из всех:** обычный `ImageFolder`: `train/<класс>/*.png`, `val/<класс>/*.png` [О] `fsvfm/util/datasets.py`. Своя папка real/fake подходит почти сразу. Есть аргумент `--device` (по умолчанию `cuda`), можно передать `mps` или `cpu`. Скрипты запуска рассчитаны на 2 GPU через `torch.distributed.launch`: на Mac запускать `python main_finetune_DfD.py ...` напрямую, возможны мелкие правки [П].

---

## 1.6 SBI: Self-Blended Images (CVPR 2022)

Источник: [О] https://github.com/mapooon/SelfBlendedImages

- **(a) Запуск.** `python3 src/inference/inference_image.py -w weights/FFraw.tar -i /path/to/image.png` [О]. В файле: `device = torch.device('cuda')` жёстко; нет `import cv2`; одна строка с табуляцией среди пробелов. Без правок не запустится даже с CUDA [О, вывод по тексту файла]. Зависимости: `efficientnet_pytorch`, `retinaface_pytorch`, dlib только для обучения. Правок на 5 строк.
- **(b) Препроцессинг.** RetinaFace (`get_model("resnet50_2020-07-20")`), **без выравнивания**. К рамке лица добавляется по 1/8 ширины и высоты с каждой стороны (в коде `w/4`, потом `*0.5` для режима test) [О] `src/inference/preprocess.py`. Размер 380×380. **Нормализации нет:** только деление на 255. Обрабатываются все лица на фото, ответ: максимум.
- **(c) Размер.** EfficientNet-B4, около 19 млн параметров [П]. Файл `FFraw.tar`, 135 МБ, Google Drive [О].
- **(d) Данные.** Только настоящие видео FF++. Подделки делаются на лету: лицо склеивается само с собой. Ловит следы склейки, то есть подмену. **Полный синтез не ловит по устройству метода** [П].
- **(e) Лицензия.** Своя: «ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY», «for your own noncommercial internal research purposes», и запрет «provide third parties access» [О]. **Публичный сервис в интернете на этих весах под вопросом.** Лучше спросить автора или использовать только для сравнения на своём компьютере.
- **(f) Дообучение.** Вся сеть, SAM поверх SGD, шаг 0.001, 100 эпох, батч 32, размер 380 [О] `src/model.py`, `base.json`. SAM делает два прохода на шаг. Нужны только настоящие лица + точки dlib (81) + рамки RetinaFace. Свои подделки код не использует. `device = torch.device('cuda')` и `model.to('cuda')` жёстко [О].

---

## 1.7 LAA-Net (CVPR 2024)

Источник: [О] https://github.com/10Ring/LAA-Net

- **(a) Запуск.** Режим одного фото есть (`sub_task: test_image` в конфиге, путь к фото аргументом `scripts/test.py`). Но в коде `.cuda()` жёстко и **тензоры в float64**: `transforms(input/255).to(torch.float64)` [О]. MPS не умеет float64 [П], значит только CPU и только после правок. Рекомендованная среда: PyTorch 1.8, CUDA 11.4.
- **(b) Препроцессинг.** RetinaFace, запас `PADDING = 0.25`, кроп 256 [О] `package_utils/images_crop.py`. Вход сети 384×384, mean 0.5, std 0.5. В режиме одного фото стоит странная жёсткая обрезка: `cv2.resize(img, (317, 317)); img = img[60:317, 30:287, :]` [О].
- **(c) Размер.** EfficientNet-B4 + FPN [П]. Веса на Dropbox, размер не проверял.
- **(d) Данные.** FF++ (настоящие + SBI или BI). Подмена.
- **(e) Лицензия.** «SnT academic license»: только академические исследования [О].
- **(f) Дообучение.** SAM, шаг 5e-5, 100 эпох, батч 8 [О]. На Mac нецелесообразно.

---

## 1.8 Xception из DeepfakeBench

Источник: [О] https://github.com/SCLBD/DeepfakeBench

- **(a) Запуск.** Скрипта для одного фото в самом DeepfakeBench нет (`training/demo.py` отдаёт 404) [О]. Есть `training/test.py` по наборам. Можно взять `demo.py` из репозитория Effort: он грузит любой детектор по конфигу, но в нём зашиты размер 224 и нормализация CLIP, для Xception их надо поменять на 256 и 0.5 [О].
- **(b) Препроцессинг.** dlib + 81 точка → 5 точек → выравнивание, `scale=1.3`, `res=256` [О] `preprocessing/preprocess.py`. В конфиге: `resolution: 256`, `mean: [0.5, 0.5, 0.5]`, `std: [0.5, 0.5, 0.5]` [О] `xception.yaml`. При загрузке: `cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)` [О].
- **(c) Размер.** `xception_best.pth`, 87,8 МБ, выпуск v1.0.1 [О] https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1 . Около 21 млн параметров [П]. В том же выпуске ещё 12 детекторов (EfficientNet-B4, F3Net, SPSL, SRM, UCF, RECCE, CORE, Capsule, FFD, Meso4) [О].
- **(d) Данные.** FF++ c23. **(e)** CC BY-NC 4.0 [О].
- **(f) Дообучение.** Вся сеть, Adam 2e-4, weight decay 5e-4, 10 эпох, батч 32, 32 кадра на видео [О]. Формат JSON DeepfakeBench. В коде обучения CUDA жёстко [П, по аналогии с копией в Effort, где это проверено].

---

## 1.9 Другие найденные модели с открытыми весами (2025-2026)

| Модель | Что это | Покрытие | Лицензия | Пригодность для проекта | Источник |
|---|---|---|---|---|---|
| **DF40: CLIP ViT-L/14** (`df40_weights/train_on_fs/clip.pth` и др.) | Обычный CLIP-L с головой, обучен на 40 методах подделки | **Подмена (10 методов), перенос мимики (13), полный синтез лица (12), правка (5)** | CC BY-NC 4.0 | Самый прямой способ закрыть «полный синтез». Веса на Google Drive, код на базе DeepfakeBench (вход 224, mean и std 0.5, шаг 1e-5, 3 эпохи) | [О] https://github.com/YZY-stack/DF40 |
| **FS-VFM ViT-L** | См. 1.5 | Подмена; есть веса для диффузионных лиц | CC BY-NC 4.0 | Хороший второй кандидат | [О] https://huggingface.co/Wolowolo/fsfm-3c |
| **Community Forensics ViT-S 384** | Детектор «сгенерировано ИИ», не только лица | Полный синтез разными генераторами | MIT | 21,8 млн параметров, файл 87 МБ. Годится как второй голос «синтез или нет» | [О] https://huggingface.co/OwensLab/commfor-model-384 |
| **OpenFake SwinV2-base** | Настоящее против ИИ на картинках из соцсетей | Полный синтез, не подмена | CC BY-NC 4.0 | 348 МБ, вход 256, логиты делить на 2.0. Путает настоящие скриншоты с текстом | [О] https://huggingface.co/bendavidsteel/openfake-swinv2-base |
| **NTIRE 2026, 4 место (HCMUS-Aqua)** | Ансамбль DINOv2-Giant + CLIP-L с LoRA | Подмена и перенос мимики с порчей качества | не указана | Три файла по 4,6-5,8 ГБ, нужны CUDA, mmcv, FlashAttention. На Mac нет | [О] https://github.com/khoalephanminh/ntire26-deepfake-challenge |
| **NTIRE 2026, AI4Good** | 6 сетей ConvNeXt и DeiT, обучены по SBI на 500 настоящих фото | Подмена | MIT | Слабый результат (AUC 0.69 на открытом тесте), но MIT и лёгкие сети | [О] https://huggingface.co/CristianLazoQuispe/RobustDeepfakeCVPR26-models |
| **NTIRE 2026, 1 место (ShallowReal)** | DINOv3-L + LoRA (ранг 32, alpha 64) и голова по нескольким токенам | то же | - | **Кода и весов не нашёл.** Отчёт говорит, что участники сдавали код организаторам, но ссылок нет | [О] https://arxiv.org/html/2604.24163 |
| **M2F2-Det (CVPR 2025)** | Детектор + LLaVA-1.5-7B с объяснениями | Подмена | MIT | Слишком тяжёлая (7 млрд параметров), среда под CUDA | [О] https://github.com/CHELSEA234/M2F2_Det |
| **xdfdet** | EfficientNet-B4 на Keras, с тепловой картой | Подмена (FF++) | CC BY-NC 4.0 | Учебный уровень (AUC 0.90 на FF++, 0.60-0.66 на DFDC), TensorFlow | [О] https://huggingface.co/mertkayacs/xdfdet |
| `prithivMLmods/*`, `dima806/*` и похожие | Любительские ViT и SigLIP на наборах с Kaggle | неясно | разные | Не брать как «сильные»: нет проверки на стандартных наборах [П] | [О] список https://huggingface.co/api/models?search=deepfake |

О конкурсе NTIRE 2026 [О] https://arxiv.org/html/2604.24163 : «only face swapping or reenactment methods were used, so no fully-synthetic images»; все картинки это кропы лиц с запасом. Вывод отчёта: «Top methods rely on large foundation models, ensembles, and degradation training».

---

## 1.10 (g) Методы дообучения простыми словами

**Обучение всей сети.** Меняются все 300 млн чисел. Сеть быстро запоминает следы конкретных методов подделки из FF++ и теряет общие знания о картинках. На новых подделках качество падает. Нужна память под градиенты и состояние оптимизатора для всех весов.

**Линейный слой поверх замороженной сети.** Сеть не трогаем, берём её выходной вектор (1024 числа) и учим только одну линейку «вектор → 2 класса» (2 тыс. чисел). Признаки можно один раз посчитать и сохранить, тогда обучение идёт секунды. Минус: сеть не может научиться смотреть на новые мелкие следы, она использует только то, что уже умела.

**Только LayerNorm (GenD).** В каждом блоке сети есть слой нормировки: он умножает каждый канал на число и прибавляет число. GenD учит только эти множители и сдвиги (102 тыс. чисел на всю сеть) и линейку в конце. Сами «мозги» (внимание и MLP) не меняются, но меняется громкость каналов на каждом этаже. Это больше свободы, чем у линейки, и в 3000 раз меньше, чем у всей сети. Но прямой и обратный проход всё равно идут через всю сеть, поэтому по времени это почти как полное обучение.

**LoRA (победитель NTIRE 2026, ранг 32).** К большой матрице весов W прибавляется маленькая поправка B·A, где A и B узкие матрицы (ширина 32). Сама W заморожена. Учатся только A и B: несколько миллионов чисел. Поправка может поворачивать признаки в любых 32 направлениях. Это сильнее LayerNorm, но авторы GenD пишут, что у них LoRA даже ранга 1 быстро переобучалась на FF++ («near-perfect training AUROC (99.99%) in two epochs, resulting in rapid overfitting») [О] https://arxiv.org/html/2508.06248 . Поэтому с LoRA нужны разнообразные данные и сильные аугментации, как у победителей конкурса.

**SVD-остаток (Effort).** Каждую матрицу внимания раскладывают на 1024 «направления» по важности (SVD). 1023 главных направления замораживают: в них знания CLIP. Учить разрешено только последнее, самое слабое направление (ранг 1) [О] `r=1024-1`. Идея: следы подделки учатся в «свободном углу», не задевая старые знания. От LoRA отличается тем, что поправка не добавляется с нуля, а берётся из самой матрицы и стоит перпендикулярно главным знаниям.

**Адаптер (Forensics Adapter, FS-Adapter, DFD-HR).** Рядом с замороженной сетью ставят маленькую новую сеть и учат только её. У Forensics Adapter это отдельная ViT-tiny, которая ищет границу склейки и подсказывает CLIP, куда смотреть (5,7 млн чисел). У FS-Adapter это два линейных слоя после сети (0,6 млн). У DFD-HR это по 4 «эксперта» в каждом блоке и маршрутизатор, который решает, какой токен какому эксперту отдать (около 100 млн). В отличие от LoRA и LayerNorm, адаптер нельзя «влить» обратно в веса сети: он остаётся отдельной частью и замедляет работу.

---

## 1.11 Сводка по кропам (самое важное для сервиса)

| Модель | Детектор | Выравнивание | Запас | Вход | Нормализация | Интерполяция |
|---|---|---|---|---|---|---|
| GenD CLIP | RetinaFace (insightface det_10g) | да, 5 точек, свой шаблон | 1.3 | меньшая сторона 224 + центр 224 | CLIP | bicubic |
| GenD PE | то же | да | 1.3 | 224 | 0.5 / 0.5 | bicubic |
| GenD DINOv3 | то же | да | 1.3 | 224 | ImageNet [П] | не проверено |
| Effort | dlib + 81 точка | да, шаблон ArcFace | 1.3 | 224 | CLIP | bilinear |
| Forensics Adapter | dlib + 81 точка | да | 1.3 | 256, внутри 224 | CLIP | cubic, внутри bilinear |
| DFD-HR | dlib + 81 точка | да | 1.3 | 448 | CLIP | bicubic внутри |
| FSFM / FS-VFM | dlib | **нет** | 1.3 (квадрат по рамке) | 224 | **своя** (VGGFace2) | bicubic |
| SBI | RetinaFace (resnet50) | **нет** | +1/8 с каждой стороны | 380 | **нет**, только /255 | cv2 по умолчанию |
| LAA-Net | RetinaFace | нет | 0.25 | 384 | 0.5 / 0.5 | bilinear |
| Xception (DFB) | dlib + 81 точка | да | 1.3 | 256 | 0.5 / 0.5 | cubic |

Практический вывод: в сервисе нужны **два пути кропа** (RetinaFace + выравнивание для GenD; dlib + выравнивание для семейства DeepfakeBench), если хочется сравнивать модели честно. Если дообучать свою модель, кроп можно выбрать один, главное: одинаковый при обучении и в сервисе.

---

# ЧАСТЬ 2. Что реально запустить на этом Mac

Как считал:
- 20 тыс. кропов × 10 эпох = 200 тыс. проходов; 100 тыс. × 10 эпох = 1 млн проходов.
- ViT-L, обучение: 3,6-6 фото/с (замер пользователя и условие задачи). ViT-B: 18-25 фото/с.
- Время проверки на отложенной части и загрузку данных не считал. Реально добавить 10-20%.
- Все числа в столбцах скорости и времени: [П], расчёт от замеров пользователя. Для сетей не ViT (EfficientNet, Xception) это грубая оценка.

| № | Модель | Инференс готовых весов на Mac | Скорость инференса | Дообучение на своих данных | 20 тыс. × 10 эпох | 100 тыс. × 10 эпох | Память | Главный риск |
|---|---|---|---|---|---|---|---|---|
| 1 | **GenD CLIP L/14** | **да, без правок** | ~20 фото/с | да, только LayerNorm + голова; свой формат папок простой | 9-15 ч | 46-77 ч | инференс 2-3 ГБ; обучение 8-11 ГБ при малом батче 16 | несовпадение кропа; bf16 на MPS; слабые alignment/uniformity при малом батче |
| 2 | **GenD PE-L** | да, без правок (нужен timm) | ~20 фото/с | да, так же | 9-15 ч | 46-77 ч | так же | то же |
| 3 | **GenD DINOv3-L** | да, но нужен вход в HF и принятие лицензии DINOv3 | ~22-25 фото/с | да, так же | 9-15 ч | 46-77 ч | так же | закрытая базовая сеть; условия её лицензии |
| 4 | **Effort** | да, с правками 2-3 строк (путь к CLIP, устройство) или через обёртку GenD | ~20 фото/с | их код: нет (CUDA + JSON); свой цикл с их модулем SVD: да | 9-15 ч | 46-77 ч | так же | веса на Google Drive; загрузка `strict=False` прячет ошибки; dlib |
| 5 | **Forensics Adapter** | да, через обёртку GenD; их код: нет | ~15 фото/с | **нет**: нужны маски границы склейки | - | - | 3-4 ГБ | CUDA в коде; без масок не учится |
| 6 | **DFD-HR** | только после правок; медленно | ~4 фото/с (5 проходов ViT-L) | практически нет | 55+ ч | 280+ ч | 4-6 ГБ инференс; обучение не влезет разумно | вход 448, 100 млн обучаемых, CUDA, спор о лицензии |
| 7 | **FSFM ViT-B** | да (CPU или MPS) | ~70 фото/с | **да, проще всех**: ImageFolder, вся сеть | 2,2-3,1 ч | 11-15 ч | инференс ~1 ГБ; обучение 4-6 ГБ | своя нормализация; кроп без выравнивания; классы наоборот |
| 8 | **FS-VFM ViT-L** | да | ~22 фото/с | да, вся сеть (3,6 фото/с) или FS-Adapter | 15 ч (вся сеть) | 77 ч | 11 ГБ при батче 16 | файл 3,6 ГБ; время |
| 9 | **SBI EfficientNet-B4** | да, после правок 5 строк | ~30-50 фото/с | только «по-своему»: учится на настоящих лицах, 100 эпох, SAM (два прохода) | 45-70 ч по их рецепту (20 тыс. настоящих × 100 эпох) | не имеет смысла | 2-4 ГБ | лицензия запрещает давать доступ третьим лицам |
| 10 | **LAA-Net** | только CPU после правок (float64) | ~3-8 фото/с на CPU | нет | - | - | 2-3 ГБ | старый код под CUDA; академическая лицензия |
| 11 | **Xception (DeepfakeBench)** | да, свой скрипт на 20 строк | ~150 фото/с | да, вся сеть, быстро | 0,5-1 ч | 3-6 ч | 1-3 ГБ | слабо переносится на новые подделки |
| 12 | **DINOv3-L + LoRA r=32** (рецепт победителя NTIRE, свои руки через `peft`) | готовых весов нет | - | да; в коде GenD есть поддержка LoRA (`peft_v2`) | 9-15 ч | 46-77 ч | 9-12 ГБ | переобучение на малом наборе; нужны сильные аугментации |
| 13 | **Линейная голова на сохранённых признаках** (любая ViT-L) | - | - | да, самый быстрый базовый вариант | 15 мин на признаки + минуты | 76 мин на признаки + минуты | 2-3 ГБ | потолок качества ниже; аугментации «на лету» не работают |
| 14 | **DF40 CLIP-L** | да, свой скрипт (обычный CLIP + линейка) | ~20 фото/с | да, вся сеть (их рецепт: шаг 1e-5, 3 эпохи) | 15 ч на 10 эпох; 4,6 ч на 3 эпохи | 77 ч; 23 ч на 3 эпохи | 11 ГБ при батче 16 | веса на Google Drive; CC BY-NC |
| 15 | **Community Forensics ViT-S** | да | 150+ фото/с | да | ~1 ч | ~5 ч | <2 ГБ | не про подмену лица |

Рейтинг по смыслу «сила × реальность на Mac»:
1. **GenD (CLIP или PE)**: запуск сразу, MIT, обучение укладывается в 10-20 часов при 20-30 тыс. кропов.
2. **Effort** через обёртку GenD: второй сильный голос на том же CLIP, только инференс.
3. **FSFM ViT-B / FS-VFM**: единственный сильный ViT-B; можно дообучить за ночь даже на 100 тыс. кропов.
4. **DF40 CLIP-L**: ради полного синтеза и правки лица.
5. Xception и SBI: как «простые базовые» для сравнения в отчёте.
6. Forensics Adapter, DFD-HR, LAA-Net: только как строки в таблице сравнения, без обучения.

### Что даёт GPU университета (одна A100)

- Авторы GenD: «State-of-the-art results are achieved within a few hours of training on a single A100 GPU» и «120 frames per second on A100 with a batch size of 1, requiring approximately 2GB of VRAM» [О] https://arxiv.org/html/2508.06248
- Их объём: 115 тыс. кадров × около 20 эпох ≈ 2,3 млн проходов. Если «несколько часов» это 3-5 часов, скорость обучения 130-210 фото/с [П, расчёт].
- На Mac тот же объём: 2,3 млн / (3,6-6 фото/с) = **106-177 часов, то есть 4,5-7,5 суток** [П].
- **Ускорение примерно в 25-45 раз** [П]. Набор 100 тыс. × 10 эпох на A100 займёт около 1,5-2,5 часа вместо 2-3 суток.
- Ещё A100 даёт батч 128 целиком (как в статье) и bf16 без сюрпризов. На Mac оба пункта под вопросом.
- Практический план: на Mac отлаживать код на 2-5 тыс. кропов (20-40 минут на прогон), полный прогон делать на GPU.

---

# ЧАСТЬ 3. Облако для учебного сервиса из Казахстана

Задача: FastAPI, на входе фото, на выходе JSON; модель ViT-B (процесс 0,8 ГБ) или ViT-L (1,8-3,7 ГБ). Российские провайдеры не рассматривались (у Yandex Cloud есть регион в Казахстане, но он исключён по условию).

## 3.1 Таблица

| Площадка | Что бесплатно | ViT-B (0,8 ГБ) | ViT-L (1,8-3,7 ГБ) | Засыпание и холодный старт | Карта | Казахстан |
|---|---|---|---|---|---|---|
| **Hugging Face Spaces, бесплатный аккаунт** | Static Space; **до 2 Gradio Space на ZeroGPU** (аккаунт старше 30 дней, почта подтверждена). **Docker и обычный Gradio Space создать нельзя: нужен PRO.** Гость тратит до 2 минут GPU в сутки, вошедший бесплатный пользователь 5 минут | да | да (ZeroGPU: половина RTX Pro 6000, 48 ГБ) | GPU выдаётся на время вызова, бывает очередь | нет | списка стран нет, **не подтверждено** |
| **Hugging Face PRO, 9 $/мес** | Docker Space на CPU Basic: **2 vCPU, 16 ГБ RAM, 50 ГБ диска** без почасовой платы; до 10 ZeroGPU Space; 40 минут GPU в сутки | да | да | засыпает после 48 часов без посещений, просыпается от первого запроса; старт контейнера + загрузка модели ~1-2 мин [П] | да (оплата) | не подтверждено |
| **Google Cloud Run** | Каждый месяц: 180 000 vCPU-секунд, 360 000 ГиБ-секунд, 2 млн запросов. Плюс пробные 300 $ на 90 дней | да (1 vCPU, 2 ГиБ) | да (2 vCPU, 4 ГиБ: около 25 часов активной работы в месяц бесплатно [П, расчёт]) | засыпает до нуля; холодный старт 20-60 с с моделью в образе [П] | да, нужен способ оплаты | Казахстана **нет в таблице стран с местной валютой**; страница говорит, что тогда счёт может быть в USD. Доступность регистрации **не подтверждена** |
| **Oracle Cloud Always Free** | Ampere A1: **2 OCPU и 12 ГБ** (1 500 OCPU-часов и 9 000 ГБ-часов в месяц); 2 микро-ВМ AMD по 1/8 OCPU и 1 ГБ; 200 ГБ диска | да | да, но ARM-CPU: 2-4 с на фото [П] | не засыпает. Но простаивающую ВМ могут забрать: 7 дней при загрузке CPU, сети и памяти ниже 20% | да; не принимают предоплаченные и виртуальные карты | «во всех регионах, где есть коммерческий OCI»; Казахстан по имени **не подтверждён**; бывает ошибка «out of host capacity» |
| **AWS (новые аккаунты)** | 100 $ кредитов сразу + до 100 $ за задания; бесплатный план закрывается через 6 месяцев или когда кончатся кредиты. Lambda: 1 млн запросов и 400 000 ГБ-секунд в месяц | да | да: память функции до 10 240 МБ, образ контейнера до 10 ГБ | холодный старт Lambda с torch 10-40 с [П] | да [П] | **да**: есть страница налогов AWS для Казахстана (НДС с 1 мая 2023 для аккаунтов в Казахстане) |
| **Azure for Students** | 100 $ на 12 месяцев, продление каждый год, пока студент. Container Apps: 180 000 vCPU-секунд, 360 000 ГиБ-секунд, 2 млн запросов. App Service: до 10 приложений, 1 ГБ, 1 час в день | да | да (Container Apps) | Container Apps засыпает до нуля; холодный старт 20-60 с [П] | **нет** | **да: Казахстан есть в официальном списке стран предложения** (счёт в USD). Нужна почта вуза; разрешённые регионы размещения ограничены политикой |
| **GitHub Student Developer Pack** | Azure 100 $ (18+); Heroku 13 $/мес на 24 месяца; Codespaces Pro; Appwrite Education 6 месяцев; домены .me и .tech на год. **DigitalOcean на странице не увидел** | Heroku: на грани (дино 512 МБ-1 ГБ [П]) | нет на Heroku; да через Azure | зависит от площадки | нет для самого набора | набор выдаётся по проверке студента; по странам не проверял |
| **Fly.io** | 1 $ кредита без карты; 5 $ использования каждый месяц после привязки карты. Машина shared-cpu-1x с 1 ГБ: 6,70 $/мес, доп. память 6 $/ГБ/мес | да (в пределах 5 $ при автоостановке) | да, 4 ГБ: около 25 $/мес при работе круглые сутки; с автоостановкой меньше [П] | автоостановка есть; за остановленную машину платится хранение образа 0,15 $/ГБ/мес | да | не подтверждено |
| **Railway** | Free: 1 $ кредитов в месяц, до 1 vCPU и 0,5 ГБ, сон через 5-10 минут. Trial: 5 $ на 30 дней, до 2 vCPU и 1 ГБ. Hobby 5 $/мес | только Trial или Hobby (1 ГБ) | нет бесплатно; платно около 10 $ за ГБ памяти в месяц | Free спит | нет для Free и Trial | не подтверждено |
| **Render** | Free: 0,1 CPU, **512 МБ RAM**, 750 часов в месяц | **нет** (0,8 ГБ > 512 МБ) | нет | засыпает через 15 минут, просыпается около 1 минуты | не указано | не подтверждено |
| **Modal** | **30 $ кредитов каждый месяц.** CPU 0,0000131 $ за ядро-секунду, память 0,00000222 $ за ГиБ-секунду, T4 0,000164 $/с (0,59 $/ч), L4 0,000222 $/с. Для аспирантов и лабораторий до 10 000 $ по программе | да | да: 2 ядра + 4 ГиБ это около 235 часов в месяц; T4 около 50 часов [П, расчёт] | засыпает до нуля; контейнер живёт 60 с после запроса (это время оплачивается); старт контейнера 1-2 с + загрузка модели | **да**: «you must have a payment method on file in order to use Modal» | не подтверждено |
| **Koyeb** | **Бесплатного уровня больше нет.** Вход: Pro 29 $/мес (включает 10 $ вычислений). На странице баннер о переходе в Mistral AI | платно | платно | - | - | - |
| **Cloudflare** | Workers AI: 10 000 нейронов в день, но только модели из каталога (из картинок: resnet-50). Containers: только на Workers Paid 5 $/мес (25 ГиБ-часов памяти, 375 vCPU-минут; типы до 4 vCPU и 12 ГиБ) | Containers: да, платно | Containers: да, тип standard-1 (4 ГиБ) и выше | Containers засыпают по таймеру | да | не проверял |
| **PS Cloud, QazCloud** | Бесплатного уровня **не нашёл**. По сторонним каталогам у PS.kz есть 7-дневная проба хостинга | - | - | - | - | местные |

## 3.2 Источники к таблице

- Hugging Face:
  - «Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts ... Free personal accounts in good standing can still host up to 2 Gradio Spaces running on ZeroGPU»; таблица железа (CPU Basic 2 vCPU, 16 GB, FREE; T4 small 0,40 $/ч); 50 ГБ диска. [О] https://huggingface.co/docs/hub/spaces-overview
  - ZeroGPU: «exclusively compatible with the Gradio SDK»; бесплатные аккаунты «verified email, account older than 30 days ... up to 2 ZeroGPU Spaces»; квоты 2 / 5 / 40 минут. [О] https://huggingface.co/docs/hub/spaces-zerogpu
  - Docker Space: порт `app_port: 7860`, пользователь с ID 1000, упомянут FastAPI. [О] https://huggingface.co/docs/hub/spaces-sdks-docker
  - Сон: «it will go to sleep if inactive for more than a set time (currently, 48 hours)». [О] https://huggingface.co/docs/hub/spaces-gpus
  - PRO 9 $/мес. [О, через пересказ страницы] https://huggingface.co/pricing
- Google Cloud:
  - Бесплатный уровень Cloud Run. [О] https://cloud.google.com/run/pricing
  - 300 $ на 90 дней, нужен способ оплаты. [О] https://docs.cloud.google.com/free/docs/free-cloud-features
  - Список стран и валют: Казахстана нет; «If your country or region is not listed here ... your Cloud Billing account might incur charges in USD». [О] https://docs.cloud.google.com/billing/docs/resources/currency
- Oracle:
  - «the first 1,500 OCPU hours and 9,000 GB hours per month for free ... equivalent to 2 OCPUs and 12 GB of memory»; правило простоя; «out of host capacity». [О] https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
  - Карты и страны. [О] https://www.oracle.com/cloud/free/faq/
  - Замечание: раньше было 4 OCPU и 24 ГБ [П]; сейчас на странице 2 и 12.
- AWS:
  - Кредиты и 6 месяцев. [О] https://aws.amazon.com/free/
  - Lambda: бесплатный объём и память. [О] https://aws.amazon.com/lambda/pricing/
  - Образ контейнера 10 ГБ. [О] https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html
  - Казахстан. [О] https://aws.amazon.com/tax-help/kazakhstan/
- Azure:
  - Условия для студентов. [О] https://azure.microsoft.com/en-us/free/students
  - Список стран с Казахстаном («Kazakhstan United States - Dollar ($) USD»). [О] https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0144p
  - Ограничение регионов политикой. [С] https://techcommunity.microsoft.com/discussions/microsoft-learn-for-educators/azure-for-students---locations-now-restricted-by-policy/4442469
- GitHub Student Developer Pack. [О, через пересказ страницы] https://education.github.com/pack
- Fly.io. [О] https://docs.fly.io/about/pricing (на странице противоречие: «$1 of credit with no credit card» и «All organizations ... require a credit card on file»)
- Railway. [О] https://railway.com/pricing
- Render. [О] https://render.com/docs/free , https://render.com/pricing
- Modal. [О] https://modal.com/pricing , https://modal.com/docs/guide/billing
- Koyeb. [О] https://www.koyeb.com/pricing
- Cloudflare. [О] https://developers.cloudflare.com/containers/pricing/ , https://developers.cloudflare.com/workers-ai/platform/pricing/ ; «только модели из каталога» [П]
- PS Cloud. [С] https://hostings.info/hosting/companies/ps-kz ; страница Astana Hub «Free Cloud resources» https://astanahub.com/en/initiatives/besplatnye-oblachnye-resursy не открылась (защита от роботов), содержание неизвестно.

## 3.3 Рекомендация

### Основной вариант: Hugging Face Spaces

Два шага:
1. **Сейчас, бесплатно:** Gradio Space на ZeroGPU. Модель работает на GPU, у Gradio есть HTTP-интерфейс с ответом в JSON. Сам FastAPI-сервис остаётся в репозитории проекта и запускается локально и в Docker; Space вызывает ту же функцию `predict`.
2. **Когда нужен «настоящий» FastAPI в интернете:** PRO за 9 $/мес и Docker Space на CPU Basic (2 vCPU, 16 ГБ).

Почему:
- веса GenD уже лежат на HF, не надо никуда их перекладывать;
- 16 ГБ RAM с большим запасом покрывают ViT-L (1,8-3,7 ГБ) и даже две модели сразу;
- для бесплатного шага не нужна карта;
- засыпание мягкое: 48 часов, а не 15 минут;
- выкладка простым `git push`.

Минусы: строгий FastAPI бесплатно не получить; нужен аккаунт старше 30 дней; списка стран нет (ограничений для Казахстана я не нашёл, но и подтверждения нет).

### Запасной вариант: Azure for Students → Azure Container Apps

Почему:
- **единственная площадка, где Казахстан прямо назван в официальном списке** и при этом **не нужна карта**;
- контейнер с FastAPI как есть, засыпание до нуля;
- бесплатный месячный объём (180 000 vCPU-секунд, 360 000 ГиБ-секунд) плюс 100 $ на год.

Минусы: нужна почта вуза, которая пройдёт проверку Microsoft (если вуз не из поддерживаемой страны, проверка может не пройти [П]); набор регионов ограничен; холодный старт десятки секунд.

Если почта вуза проходит и нужен именно бесплатный FastAPI, эти два варианта стоит поменять местами.

Третий на замену: **Modal** (30 $ в месяц хватит с большим запасом, есть T4, FastAPI поддержан; нужна карта) или **Google Cloud Run** (тот же объём, что у Azure; нужна карта; Казахстан не подтверждён).

Не подходят: Render Free (512 МБ), Railway Free (0,5 ГБ), Koyeb (нет бесплатного), Heroku из набора GitHub (мало памяти), Workers AI (нельзя свою модель).

Совет для любого облака: в образ контейнера класть **только зрительную часть сети с весами GenD** (1,2 ГБ) и собирать модель без `from_pretrained` базовой сети. Иначе при каждом холодном старте будет качаться весь CLIP (ещё около 1,7 ГБ).

---

# Что не удалось проверить

1. **Реальный запуск на MPS.** Веса не скачивались, ни одна модель не запускалась. Скорости, память и «работает без правок» это выводы по коду и расчёты от замеров пользователя.
2. **bf16 на MPS** в обучающем коде GenD (PyTorch 2.14): не проверено.
3. **Препроцессор DINOv3** (размер, нормализация, интерполяция): файл закрыт (401).
4. **Содержимое весов на Google Drive** (Effort, Forensics Adapter, DFD-HR, SBI, DF40): видел только имена и размеры на странице подтверждения. Веса LAA-Net на Dropbox не смотрел.
5. **Лицензия DFD-HR**: файл LICENSE (Apache-2.0) и README (CC BY-NC 4.0) противоречат друг другу.
6. **Число обучаемых параметров DFD-HR** (около 100 млн): мой расчёт по коду.
7. **Код и веса победителя NTIRE 2026 (ShallowReal)** и второго места: не нашёл.
8. **Модели `KoreaPeter/ms-eff-gcvit-*`** (самые скачиваемые по слову deepfake): карточки закрыты.
9. **Google Cloud в Казахстане**: страны нет в таблице местных валют; открыта ли регистрация платёжного аккаунта, по официальной странице не подтвердил.
10. **Oracle в Казахстане**: только общая фраза про регионы.
11. **Hugging Face, Modal, Render, Railway, Fly.io**: списков стран не нашёл. Пройдёт ли оплата картой казахстанского банка, не проверял.
12. **Свои маршруты FastAPI внутри Gradio Space на ZeroGPU**: не проверено.
13. **GitHub Student Developer Pack**: DigitalOcean на странице не увидел; возможно, часть предложений подгружается отдельно.
14. **PS Cloud и QazCloud**: официальных страниц с бесплатным уровнем не нашёл; страница Astana Hub не открылась.
15. **Требование карты** у AWS и Render: по памяти или не указано на странице.
16. **Скорость EfficientNet-B4 и Xception на MPS**: оценка без замера.
17. **Точное время «a few hours» у авторов GenD**: числа нет, ускорение A100 посчитано для 3-5 часов.
