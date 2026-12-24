# Обзор литературы: детекция подделок лица по одному кадру

В обзоре 66 работ: 6 опорных работ 2019–2023 годов и 60 работ с 2024 по ноябрь 2026 года. По каждой указано,
какая сеть используется, что в ней обучается, на каких данных модель учат и на каких проверяют. Обзор отвечает на
три вопроса проекта: какую модель взять, на чём учить и как честно проверять перенос на незнакомые подделки.

## Выводы

1. **Обучают почти всегда на FaceForensics++.** Он участвует в обучении в 34 из 36 работ до середины 2025 года и в
   22 из 30 более поздних. Причина: подделка и оригинал взяты из одного видео, поэтому модель не может опереться на
   фон или человека.
2. **Проверяют на чужих наборах.** Чаще всего это Celeb-DF (около 50 работ из 66), DFDC (40), DFD (33), DFDCP (29) и
   WildDeepfake (21). Качество внутри своего набора авторы не считают доказательством.
3. **Сеть-основа сменилась.** В 2024 году половина работ использует EfficientNet-B4. В 2025–2026 годах основой стали
   CLIP ViT-L/14, DINOv3 и Perception Encoder, а свёрточные сети остались для сравнения.
4. **Большую сеть не дообучают целиком.** Меняют малую часть: слои нормализации (GenD, 0,03% весов), LoRA, адаптеры.
   Полное дообучение ухудшает перенос: у GenD AUC 0,57 против 0,912.
5. **Подделки можно создавать при обучении.** Face X-ray, SBI, LAA-Net и BlenD учатся на склейках настоящих лиц. Подход
   хорошо ловит вклейку и хуже работает на лицах, созданных целиком.
6. **OpenForensics для проверки переноса не использовали.** В этих 66 работах на нём учат дважды, и оба раза проверяют
   на нём же. Поэтому вопрос проекта о переносе с OpenForensics остаётся открытым.

## Что взято в проект

| Работа | Что использую |
| --- | --- |
| [OpenForensics](https://arxiv.org/abs/2107.14480), ICCV 2021 | основной датасет |
| [FaceForensics++](https://arxiv.org/abs/1901.08971), ICCV 2019 | деление данных по источнику, запас 1,3 вокруг лица |
| [CNNDetection](https://arxiv.org/abs/1912.11035), CVPR 2020 | схему «обучение на одном наборе, проверка на чужих», проверку аугментаций по одной |
| [SBI](https://arxiv.org/abs/2204.08376), CVPR 2022 | обучение на склейках настоящих лиц, чекпойнт 5 |
| [UnivFD](https://arxiv.org/abs/2302.10174), CVPR 2023 | простую модель поверх замороженной сети |
| [DeepfakeBench](https://arxiv.org/abs/2307.01426), NeurIPS 2023 | единую подготовку лица для всех моделей |
| [DF40](https://arxiv.org/abs/2406.13495), NeurIPS 2024 | проверку, что модель не выучила подсказку вместо подделки |
| [Effort](https://arxiv.org/abs/2411.15633), ICML 2025 | дообучение малой части большой сети, чекпойнт 6 |
| [GenD](https://arxiv.org/abs/2508.06248), WACV 2026 | рецепт дообучения, метрику TPR при FPR 1%, пары «оригинал и подделка» |
| [PairCLIP-SWA](https://arxiv.org/abs/2610.37874), arXiv 2026 | предупреждение: высокое качество на своей валидации может обманывать |

## Работы 2019 – первой половины 2025 года

Сокращения: FF++ это FaceForensics++, c23 и HQ лёгкое сжатие, c40 и LQ сильное; FS подмена лица, FR перенос мимики,
EFS лицо, созданное целиком, FE правка лица; T2I и I2I генерация по тексту и по картинке.

| № | Работа | Площадка | Модель и что обучается | Обучение | Проверка |
| :-: | --- | --- | --- | --- | --- |
| 1 | [FF++](https://arxiv.org/abs/1901.08971) | ICCV 2019 | Сравнивают несколько сетей, лучшая: XceptionNet (обучается целиком) | FF++ (свой набор), все три степени сжатия: raw, HQ (c23), LQ (c40) | Только FF++ |
| 2 | [Face X-ray](https://arxiv.org/abs/1912.13458) | CVPR 2020 | HRNet (обучается целиком), выход: карта границы склейки | FF++ и набор BI: склейки из настоящих кадров FF++ | Невиданные методы FF++, DFD, DFDC (preview), Celeb-DF v1 |
| 3 | [F3-Net](https://arxiv.org/abs/2007.09355) | ECCV 2020 | Две ветви Xception (ImageNet), обучаются целиком | FF++ (LQ, HQ, RAW) | Только FF++ |
| 4 | [SBI](https://arxiv.org/abs/2204.08376) | CVPR 2022 | EfficientNet-B4 (ImageNet), обучается целиком | Только настоящие видео FF++ и псевдоподделки: лицо склеено само с собой | Celeb-DF v2, DFD, DFDC, DFDCP, FFIW (в приложении ещё FaceShifter и DeeperForensics) |
| 5 | [UCF](https://arxiv.org/abs/2304.13949) | ICCV 2023 | Xception (изменённый, ImageNet) как кодировщик плюс декодер, обучается целиком | FF++ HQ (c23) | Celeb-DF, DFDC, DFD |
| 6 | [DeepfakeBench](https://arxiv.org/abs/2307.01426) | NeurIPS 2023 (Datasets and Benchmarks) | Бенчмарк: 15 детекторов; основы Xception, ResNet-34, EfficientNet-B4 и др. | FF++ c23 (основной режим) | Celeb-DF v1, Celeb-DF v2, DFD, DFDC, DFDCP, UADFV, FaceShifter, DeeperForensics-1.0 |
| 7 | [LSDA](https://arxiv.org/abs/2311.11278) | CVPR 2024 | EfficientNet-B4 (итоговая сеть-ученик), обучается целиком; при обучении есть вспомогательные кодировщики | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFD, DFDC, DFDCP |
| 8 | [LAA-Net](https://arxiv.org/abs/2401.13856) | CVPR 2024 | EfficientNet-B4 плюс своя пирамида признаков E-FPN, обучается целиком | Только настоящие кадры FF++ и псевдоподделки (BI или SBI) | Celeb-DF v2, DFD, DFDC, WildDeepfake |
| 9 | [PG-FDD (fairness)](https://arxiv.org/abs/2402.17229) | CVPR 2024 | Xception, обучается целиком | FF++ (пять методов, включая FaceShifter) с разметкой пола и расы | DFD, DFDC, Celeb-DF |
| 10 | [ProDet](https://arxiv.org/abs/2408.17052) | NeurIPS 2024 | EfficientNet-B4, обучается целиком | FF++ HQ (c23): настоящие, подделки и псевдоподделки из настоящих кадров FF++ | Celeb-DF v1, Celeb-DF v2, DFDCP, DFDC |
| 11 | [DF40](https://arxiv.org/abs/2406.13495) | NeurIPS 2024 (Datasets and Benchmarks) | Набор данных и бенчмарк: Xception, SRM, SPSL, RECCE, RFM (все на Xception), SBI, CLIP-base, CLIP-large, I3D (видео) | DF40 (свой, часть в домене FF++), а также FF++ (c23 по умолчанию) | DF40 в домене Celeb-DF, 9 методов «только для теста» (неизвестный домен), перекрёстно FF++ и Celeb-DF |
| 12 | [FreqBlender](https://arxiv.org/abs/2404.13872) | NeurIPS 2024 | EfficientNet-B4 как детектор, обучается целиком; отдельная сеть FPNet делит частоты | Настоящие кадры FF++ плюс псевдоподделки (SBI и смешивание частот); сравнивают варианты raw и c23 | Celeb-DF, DFDC, DFDCP, FFIW |
| 13 | [DiffusionFake](https://arxiv.org/abs/2410.04372) | NeurIPS 2024 | EfficientNet-B4 или ViT-B (обучаются целиком); замороженный Stable Diffusion 1.5 нужен только при обучении | FF++ HQ (c23) | Celeb-DF, WildDeepfake, DFDCP, DFD, DiffSwap |
| 14 | [CLIPping](https://arxiv.org/abs/2402.12927) | ICMR 2024 | CLIP ViT-Large; сравнивают 4 способа: подбор подсказок (CoOp, лучший, CLIP заморожен), адаптер, линейная голова, полное дообучение | ProGAN (200 тыс. картинок из набора Wang et al. 2020) | 21 набор картинок от GAN, диффузионных и коммерческих генераторов (не только лица) |
| 15 | [CFM](https://arxiv.org/abs/2304.12489) | IEEE TIFS 2024 (том 19) | EfficientNet-B4 (ImageNet), обучается целиком | FF++ C23 (и отдельно C40) | Celeb-DF, WildDeepfake, DFDC, DFD, DeeperForensics-1.0 |
| 16 | [CDFA](https://arxiv.org/abs/2409.14444) | ECCV 2024 | Swin Transformer V2-Base (ImageNet), обучается целиком | FF++ HQ (c23) | Celeb-DF v2, DFDCP, DFDC, WildDeepfake |
| 17 | [DD-VQA](https://arxiv.org/abs/2402.00126) | ECCV 2024 | BLIP (зрительная часть ViT-B/16), дообучается; признаки добавляют к Xception, HiFi-Net, SBI, RECCE | FF++ с текстовой разметкой DD-VQA (своей); детекторы учат на FF++ c40 | Celeb-DF, WildDeepfake |
| 18 | [DiFF](https://arxiv.org/abs/2401.15859) | ACM MM 2024 | Набор данных и бенчмарк: Xception, F3-Net, EfficientNet, DIRE; плюс добавка EGR к готовым детекторам | FF++, DiffusionForensics, части DiFF (свой набор) | Четыре части DiFF: T2I, I2I, FS, FE |
| 19 | [GenFace](https://arxiv.org/abs/2402.02003) | IEEE TIFS 2024 (том 19) | Своя сеть CAEL (трансформер: внешний вид плюс края), обучается целиком | GenFace (свой набор); для перекрёстной проверки учат на FF++ | FF++, DFDC, Celeb-DF, DeeperForensics-1.0; внутри GenFace между генераторами |
| 20 | [FoCus](https://arxiv.org/abs/2409.01030) | IEEE TIFS 2024 | ViT-Small строит карты подделки; оценочная модель: EfficientNet-B4 плюс FPN | FF++ HQ и LQ | Celeb-DF, WildDeepfake, DFDC, DFDCP |
| 21 | [MoE-FFD](https://arxiv.org/abs/2404.08452) | IEEE TDSC 2025 (arXiv 2024) | ViT-Base (ImageNet-21K) заморожен; обучаются только LoRA и адаптеры со смесью экспертов | FF++ C23 | Celeb-DF v2, WildDeepfake, DFDCP, DFD, DeeperForensics-1.0, DF40 |
| 22 | [RepDFD](https://arxiv.org/abs/2409.02664) | AAAI 2025 | CLIP ViT-L полностью заморожен; обучается только добавка к входной картинке (0,078 млн параметров) и текстовые подсказки по лицу | FF++ HQ (c23) | Celeb-DF v2, DFDCP, DFDC, WildDeepfake |
| 23 | [UDD](https://arxiv.org/abs/2501.04376) | AAAI 2025 | CLIP ViT-B/16 заморожен; обучаются малые добавки типа LoRA (ранг 4) | FF++ c23 | Celeb-DF, DFDCP, DFDC, DFD |
| 24 | [ED4](https://arxiv.org/abs/2408.06779) | IEEE TIP 2025 (arXiv 2024) | Xception (ImageNet), обучается целиком | FF++ HQ (c23) | Celeb-DF v1, Celeb-DF v2, DFD, DFDC, DF40, DiffusionFace |
| 25 | [Forensics Adapter](https://arxiv.org/abs/2411.19715) | CVPR 2025 (расширенная версия: TPAMI 2026) | CLIP ViT-L/14 заморожен; обучается лёгкий адаптер и немного слоёв | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFDC, DFDCP, DFD, WildDeepfake |
| 26 | [Effort](https://arxiv.org/abs/2411.15633) | ICML 2025 | CLIP ViT-L/14; веса раскладывают через SVD: главные компоненты заморожены, обучается остаток | FF++ c23 (лица); ProGAN (общие картинки) | Celeb-DF v2, DFD, DFDC, DFDCP, DeeperForensics-1.0, WildDeepfake, FFIW; 8 методов подмены из DF40; UniversalFakeDetect, GenImage |
| 27 | [FSFM](https://arxiv.org/abs/2412.12032) | CVPR 2025 | ViT-B/16; сначала самообучение на лицах VGGFace2 без меток, потом полное дообучение | Предобучение: VGGFace2 (3,3 млн лиц); дообучение: FF++ c23 (для DiFF только часть DeepFakes) | Celeb-DF v2, DFDC, DFDCP, WildDeepfake; DiFF (T2I, I2I, FS, FE); ещё защита от предъявления фото |
| 28 | [AI-Face](https://arxiv.org/abs/2406.00783) | CVPR 2025 | Набор данных и бенчмарк справедливости: 12 детекторов (Xception, EfficientNet-B4, ViT-B/16, F3Net, SPSL, SRM, UCF, UnivFD на CLIP, CORE, три «справедливых») | AI-Face (свой): кадры из FF++, DFDC, DFD, Celeb-DF v2, плюс 10 GAN и 8 диффузионных моделей; настоящие из FFHQ и IMDB-WIKI | Тестовая часть AI-Face; обобщение справедливости: CCv2, DF-Platter, GenData |
| 29 | [VB-StA](https://arxiv.org/abs/2408.17065) | CVPR 2025 | CLIP ViT-L/14 заморожен; обучается пространственно-временной адаптер; вход: клип из 8 кадров | FF++ c23 плюс видео-псевдоподделки | Celeb-DF v2, DFD, DFDC, DFDCP, DeeperForensics-1.0, WildDeepfake, FFIW |
| 30 | [M2F2-Det](https://arxiv.org/abs/2503.20188) | CVPR 2025 | Детектор EfficientNet-B4 плюс CLIP ViT-L/14-336 плюс языковая модель Vicuna-7b для объяснений | FF++ (c23 и c40); для перекрёстной проверки: настоящие и псевдоподделки из FF++ | Celeb-DF, WildDeepfake, DFD, DFDC, FFIW; DD-VQA для объяснений |
| 31 | [SUR-LID](https://arxiv.org/abs/2411.11396) | CVPR 2025 | EfficientNet-B4, обучается целиком; дообучение по очереди на новых наборах | По очереди: SDv21 (DiffusionFace), FF++, DFDCP, Celeb-DF v2; либо FF++, MCNet, BlendFace, StyleGAN3 из DF40; либо FF++, DFDCP, DFD, Celeb-DF | Невиданные наборы, в том числе SDv15 |
| 32 | [DeepFake-Adapter](https://arxiv.org/abs/2306.00863) | IJCV 2025 (arXiv 2023) | ViT-Base (ImageNet-21K) заморожен; обучаются два вида адаптеров (около 20% от числа параметров ViT) | FF++ c23 и c40 (часто только части DeepFakes и FaceSwap) | Celeb-DF, DFDC, DeeperForensics-1.0; ещё проба на диффузионных картинках |
| 33 | [MFCLIP](https://arxiv.org/abs/2409.09724) | IEEE TIFS 2025 (том 20) | CLIP ViT-B/32 и ветви шума и текста | GenFace; для перекрёстной проверки FF++ | GenFace между генераторами и типами; FF++, DFDC, Celeb-DF, DeeperForensics-1.0 |
| 34 | [FreqDebias](https://arxiv.org/abs/2509.22412) | CVPR 2025 | ResNet-34 (ImageNet), обучается целиком | FF++ HQ (c23) | Celeb-DF v1, Celeb-DF v2, DFD, DFDCP, DFDC |
| 35 | [VLFFD](https://arxiv.org/abs/2502.20698) | CVPR 2025 | CLIP с ViT-L, дообучается вместе с текстовой ветвью; отдельно дообучают LLaVA | FF++ HQ (c23) плюс свои текстовые описания подделок (FFTG) | DFD, DFDCP, WildDeepfake, Celeb-DF |
| 36 | [KFD (LVLM-DFD)](https://arxiv.org/abs/2503.14853) | ICML 2025 | Кодировщик ImageBind-Huge плюс языковая модель Vicuna-7B (схема PandaGPT) | Только настоящие данные FF++ с псевдоподделками | Celeb-DF v1, Celeb-DF v2, DFD, DFDCP, DFDC, DF40 |

## Работы второй половины 2025 – ноября 2026 года

| № | Работа | Площадка | Модель и что обучается | Обучение | Проверка |
| :-: | --- | --- | --- | --- | --- |
| 37 | [GenD](https://arxiv.org/abs/2508.06248) | WACV 2026 | Три варианта: CLIP ViT-L/14, Perception Encoder (PE core L), DINOv3 ViT-L/16. Обучаются только слои LayerNorm и линейная голова (около 0,03% весов) | FF++ c23 (около 115 тыс. кадров). Своя валидация из частей CDF++, DeepSpeak, FFIW | 14 наборов, среди них Celeb-DF v2, Celeb-DF++, DFDC, DFD, FFIW, DeepSpeak, KoDF, FakeAVCeleb |
| 38 | [DFD-HR](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_DFD-HR_Generalizable_Deepfake_Detection_via_Hierarchical_Routing_Learning_CVPR_2026_paper.html) | CVPR 2026 | CLIP ViT-L/14; обучается малая часть: маршрутизация по слоям и токенам, смесь экспертов | FF++ | Celeb-DF v2, FaceShifter, DFD, DFDC, DFDCP, DeeperForensics, WildDeepfake, FFIW, 8 методов подмены из DF40 |
| 39 | [ScaleDF](https://arxiv.org/abs/2510.16320) | arXiv, октябрь 2025 | По умолчанию ViT-B (предобучение ImageNet-21K), простая бинарная классификация. Сравнивают ViT-S, M, B, L, H и предобучение CLIP и SigLIP 2 | ScaleDF: 5,8 млн настоящих лиц из 51 набора и 8,8 млн подделок от 102 методов | Свой тест ScaleDF и 6 чужих: DFD, Celeb-DF v2, WildDeepfake, ForgeryNet, DeepFakeFace, DF40 |
| 40 | [Celeb-DF++ (бенчмарк)](https://arxiv.org/abs/2507.18015) | arXiv, июль 2025 | Проверяют 24 готовых детектора (от MesoNet, Xception, EfficientNet-B4 до ForAda и Effort) | FF++ (HQ) | Celeb-DF v1, Celeb-DF v2, Celeb-DF++ (22 метода подделки) |
| 41 | [MFFI (бенчмарк)](https://arxiv.org/abs/2509.05592) | ACM MM 2025 | Xception и три детектора на Xception (SRM, SPSL, RFM), код DeepfakeBench | Обучающая часть MFFI. Для сравнения: DF40-FS и FF++ c23 | Свои Test и Test-D (с ухудшением качества). Чужие: Celeb-DF v1, Celeb-DF v2, DFD, DFDC |
| 42 | [HICOM](https://arxiv.org/abs/2507.14807) | ICCV 2025 | Несколько модулей признаков и языковая модель для объяснений | FFIW, OpenForensics, DF-Platter (учат и проверяют на одном и том же наборе). Для переноса: DF-Platter или FFIW | Те же наборы и ManualFake как невиданный |
| 43 | [FakeRadar](https://arxiv.org/abs/2512.14601) | ICCV 2025 | CLIP ViT-B/16 заморожен, обучаются вставки ST-Adapter. Вход: видеоклипы | FF++ (HQ) | Celeb-DF v2, DFD, DFDC, DFDCP |
| 44 | [FakeSTormer](https://arxiv.org/abs/2501.01184) | ICCV 2025 | TimeSformer (переработанный), старт с весов MAE, обучается весь | FF++ c23, только настоящие видео, подделки создаются при обучении (SBV, «самосмешанные видео») | Celeb-DF v2, DFD, DFDCP, DFDC, WildDeepfake, DiffSwap, DF40 |
| 45 | [BlenD](https://arxiv.org/abs/2605.10334) | arXiv, май 2026 | PE core L по умолчанию, также CLIP ViT-L/14 и DINOv3 ViT-L/16 | Без настоящих дипфейков: псевдоподделки SBI из 25 тыс. настоящих лиц ScaleDF. Авторы сообщили о пересечении этих лиц с тестами и готовят новую версию | 15 наборов: FF++, Celeb-DF v2, Celeb-DF++, DFDC, FFIW, DFD, DeepSpeak v1.1 и v2.0, FakeAVCeleb, KoDF, DFDM, PolyGlotFake, IDForge, RedFace |
| 46 | [PairCLIP-SWA](https://arxiv.org/abs/2610.37874) | arXiv, октябрь 2026 | OpenCLIP ViT-L/14, блоки размораживают постепенно, веса усредняют по ходу обучения (SWA) | DF-Wild-Cup (IEEE SP Cup 2025: Celeb-DF v1 и v2, FF++, DFD, FaceShifter, UADFV, DFDCP, DFDC в обработке DeepfakeBench). Второй прогон: набор, сделанный из OpenForensics | Проверка «у себя»: валидация DF-Wild-Cup и тестовая часть набора из OpenForensics (10 905 изображений) |
| 47 | [NTIRE 2026 (отчёт)](https://arxiv.org/abs/2604.24163) | Отчёт соревнования NTIRE 2026, arXiv, апрель 2026 | 1 место (ShallowReal): DINOv3-Large с LoRA (ранг 32) и голова по нескольким токенам. 3 место (AntInternational): ансамбль на DINOv3. У других команд: CLIP ViT-L/14 с LoRA, DINOv3 ViT-B/16 с линейной головой | Организаторы дали 1000 изображений (метод FaceSwap плюс ухудшения качества). Любые открытые наборы разрешены. AntInternational добавляли набор DDL | Закрытые публичный и приватный тесты по 1000 изображений с неизвестными ухудшениями |
| 48 | [LOGER](https://arxiv.org/abs/2604.03558) | arXiv, апрель 2026, 2 место NTIRE 2026 | Ансамбль из 5 моделей: DINOv3-H (две), MetaCLIP2-H, DINOv3-L (две, по патчам). Ответы складывают в логитах | 1000 изображений соревнования и выборки из пула около 700 тыс.: HydraFake, FF++, DF40, Celeb-DF, ScaleDF | Валидация NTIRE; по протоколу Effort 5 наборов и 8 методов DF40 |
| 49 | [HCMUS-Aqua](https://arxiv.org/abs/2604.25889) | arXiv, апрель 2026, 4 место NTIRE 2026 | DINOv2-Giant с LoRA (ранг 32) в двух потоках, в третьем добавлен замороженный CLIP-Large | Пул из 14 наборов: FF++, UADFV, Celeb-DF v2, Celeb-DF++ (v3), DFD, DFDC, DFDCP, FaceShifter, DeeperForensics-1.0, DDL, DF40, FFIW, HiDF, RedFace | Тесты NTIRE 2026 |
| 50 | [DISCERN](https://arxiv.org/abs/2607.28769) | arXiv, июль 2026 | CLIP ViT-L/14, заморожен кроме LayerNorm, плюс два малых потока (признаки лица и структура) | FF++ c23, пары «настоящее и подделка из одного видео» | Celeb-DF v2, Celeb-DF++ (v3), DFDC, DFDCP, DFD |
| 51 | [RedFace (бенчмарк)](https://arxiv.org/abs/2510.08067) | arXiv, октябрь 2025 | Проверяют 6 детекторов: Xception, CViT, F3Net, GramNet, DIRE, UFD | Каждый детектор на своём исходном наборе (FF++, DFDC, GenImage, DiFF). Отдельно: обучение на самом RedFace | RedFace: более 60 тыс. изображений и 1000 видео, сделаны на 9 коммерческих онлайн-сервисах |
| 52 | [MARS](https://arxiv.org/abs/2611.12508) | arXiv, ноябрь 2026 | Perception Encoder (PE-Core-L) заморожен. Два пути: разности признаков между кадрами и масштабами, и «смысловой» путь с настройкой нормализаций | FF++ c23 и GTA-V | Celeb-DF v2, DeepFake-TIMIT, HiFiFace, UADFV, GenVideo, DF26 |
| 53 | [SGSI](https://arxiv.org/abs/2606.00098) | arXiv, май 2026 | DINOv3 ViT-L/16 заморожен (признаки 20-го блока) и замороженный разборщик лица FaRL. Обучается только линейный классификатор на токенах области рта | FF++ c23 (15 кадров на видео) | Celeb-DF v2, DFD |
| 54 | [DBCF](https://arxiv.org/abs/2609.34720) | arXiv, сентябрь 2026 | CLIP ViT-L/14-336 (общий смысл) и DINOv3 ViT-L/16 (мелкие детали), модуль слияния | FF++ c23 | Celeb-DF v2, DFDC, DFDCP. Пять методов подмены из DF40 |
| 55 | [DFF-Adapter](https://arxiv.org/abs/2511.12107) | AAAI 2026 | DINOv2-Large с регистрами заморожен, обучаются вставки DFF-Adapter (эксперты LoRA, ранг 16). Вторая задача: угадать тип подделки | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFDCP, DFDC, DF40 (включая полный синтез: StyleGAN3, DiT, PixArt и др.) |
| 56 | [Veritas](https://arxiv.org/abs/2508.21048) | ICLR 2026 (Oral) | Мультимодальная языковая модель InternVL3-8B, дообучение LoRA (ранг 128), затем обучение с подкреплением | Свой набор HydraFake, обучающая часть 48 тыс. изображений (настоящие из 5 наборов, подделки из FF++, DF40, FFIW и свои) | HydraFake, четыре уровня: «свой» домен, новые модели, новые типы подделки, новые домены (VFHQ, UADFV, FFIW). Также AIGIBench |
| 57 | [VIPGuard](https://arxiv.org/abs/2505.19582) | NeurIPS 2025 | Мультимодальная языковая модель Qwen-2.5-VL-7B и готовые модели распознавания лиц. Три этапа дообучения. Нужен эталонный снимок человека | Свой набор VIPBench (описания лиц и пары «тот же или другой человек») | VIPEval (22 личности, 7 методов подмены и 7 методов полного синтеза). Также Celeb-DF и часть DF40 с одним эталонным фото |
| 58 | [WMamba](https://arxiv.org/abs/2501.09617) | ACM MM 2025 | VMamba-S (предобучение ImageNet-1K) с вейвлет-модулями | FF++, только настоящие видео, подделки создаются склейкой (SBI) | Celeb-DF v2, DFDC, DFDCP, FFIW |
| 59 | [VLAForge](https://arxiv.org/abs/2603.24454) | CVPR 2026 | OpenCLIP ViT-L/14, зрительная и текстовая части заморожены. Обучается малый ForgePerceiver (ViT-tiny с нуля) | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFDC, DFD. Полный синтез из DF40 (5 генераторов на базе Celeb-DF v2) |
| 60 | [TSRL](https://arxiv.org/abs/2603.24139) | CVPR 2026 | Это способ обучения, а не сеть: надстройка над готовыми детекторами DeepfakeBench (IID, CLIP, CORE, UCF, ProDet, Effort) | FF++ c23 | Celeb-DF v2, DFD, DFDC, DFDCP. Восемь методов подмены из DF40 |
| 61 | [R2M](https://arxiv.org/abs/2509.24367) | ECCV 2026 | CLIP ViT-L/14. Три модели-специалиста (FS, FR, EFS) сливают в одну | DF40 (24 метода, по 8 на тип), сжатие c23 | DF40, три протокола: тот же домен FF, домен Celeb-DF, невиданные методы (DeepFaceLab, HeyGen, Midjourney, WhichFaceIsReal, StarGAN, StarGAN v2, StyleCLIP, CollabDiff) |
| 62 | [muFlow](https://arxiv.org/abs/2606.30528) | ECCV 2026 | ResNet50 (ImageNet-1K) заморожен, обучается только нормализующий поток. Подход «знаю только настоящие» | Только настоящие лица FFHQ | Настоящие из CelebA-HQ и подделки невиданных генераторов из набора WILD |
| 63 | [DiCoME](https://arxiv.org/abs/2606.01885) | ICML 2026 | CLIP ViT-L/14 заморожен, LoRA (ранг 8) в слоях внимания. В абляции ViT-B/16 и DINOv2 хуже | FF++ c23 | Celeb-DF v2, DFD, DFDC, DeeperForensics, WildDeepfake, Celeb-DF++ (v3) |
| 64 | [TwinD](https://arxiv.org/abs/2611.25935) | arXiv, ноябрь 2026 | PE core L, LoRA и линейная голова | Настоящие кадры FF++ и Casual Conversations v2; подделки: 4 метода FF++ и «близнецы» (реконструкции автоэнкодером и вклейки) | 19 наборов. С вклейкой: DFD, FaceShifter, Celeb-DF v2, FFIW, FakeAVCeleb, DFDM, PolyGlotFake, IDForge, DeepSpeak v1.1, HiDF. Полный синтез: TalkingHeadBench, OmniFake, DigiFakeAV, MintVid, DF26. Смешанные: Celeb-DF++, DeepSpeak v2.0, RedFace, HydraFake |
| 65 | [GazeCLIP](https://arxiv.org/abs/2603.29295) | IEEE TIFS 2026 | CLIP (заморожен), LoRA (ранг 8) и модуль взгляда | Свой набор из GenFace, DF40, CelebA-HQ, Celeb-DF++, FFHQ | Свой тест с невиданными генераторами. Чужие: WildDeepfake, Celeb-DF, DFDC |
| 66 | [LAA-X](https://arxiv.org/abs/2604.04086) | arXiv, апрель 2026 (расширение LAA-Net) | Два варианта: LAA-Net на EfficientNet-B4 и LAA-Former на обычном ViT (S и B) | FF++, только настоящие кадры, подделки создаются склейкой | Celeb-DF v2, DFD, DFDC, DFDCP, WildDeepfake, DiffSwap (диффузионная подмена), DF40 |
