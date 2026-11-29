# Обзор, часть 2: свежие работы по детекции подделок лица (ICCV 2025 и позже, до ноября 2026)

Дата составления: 29 ноября 2026 года.

Как читать:
- В таблице 30 работ. Для каждой открыт первоисточник: страница arXiv (abs и HTML-текст статьи) или страница CVF. PDF-файлы не скачивались.
- Сокращения типов подделки: FS: подмена лица (face swap); FR: перенос мимики (reenactment); EFS: полный синтез лица; FE: правка лица (атрибуты); TF: "говорящая голова".
- "Не указано" значит: на открытых страницах я этого не увидел. Это не значит, что этого нет в статье.
- "FF++ c23" и "FF++ (HQ)" это одна и та же версия сжатия.
- Строки с пометкой "бенчмарк" описывают набор данных, а не новый детектор: там в колонке сети перечислены сети, которые авторы проверяли.

## Таблица

| № | Короткое имя | Полное название | Площадка, год | URL (открыт, название совпало) | Сеть-основа и что обучается | На чём обучают | На чём проверяют (чужие наборы) | Типы подделки | Оценка по кадрам или видео | Код и веса |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | GenD | Deepfake Detection that Generalizes Across Benchmarks | WACV 2026 (площадка по README репозитория) | https://arxiv.org/abs/2508.06248 | Три варианта: CLIP ViT-L/14, Perception Encoder (PE core L), DINOv3 ViT-L/16. Обучаются только слои LayerNorm и линейная голова (около 0,03% весов) | FF++ c23 (около 115 тыс. кадров). Своя валидация из частей CDF++, DeepSpeak, FFIW | В аннотации 14 наборов. В тексте названы: Celeb-DF v2, Celeb-DF++, DFDC, DFD, FFIW, DeepSpeak v1.1 и v2.0, KoDF, FakeAVCeleb, DFDM, PolyGlotFake, IDForge (и FF++ как "свой") | FS, FR (и TF в DeepSpeak) | Модель кадровая. Отчёт: AUROC по видео (среднее по 32 кадрам) | https://github.com/yermandy/GenD , веса на Hugging Face (коллекция yermandy/gend) |
| 2 | DFD-HR | DFD-HR: Generalizable Deepfake Detection via Hierarchical Routing Learning | CVPR 2026 | https://openaccess.thecvf.com/content/CVPR2026/html/Sun_DFD-HR_Generalizable_Deepfake_Detection_via_Hierarchical_Routing_Learning_CVPR_2026_paper.html | CLIP ViT-L/14 (на странице проекта также названы SigLIP и BEiT-v2). Обучается малая часть: маршрутизация по слоям и токенам, смесь экспертов | FF++ (выложен чекпойнт "CLIP-L14 + DFD-HR, обучен на FaceForensics++"). Версия сжатия на открытых страницах не указана | По README: Celeb-DF v2, FaceShifter, DFD, DFDC, DFDCP, DeeperForensics, WildDeepfake, FFIW, 8 методов подмены из DF40 (UniFace, BlendFace, MobileSwap, e4s, FaceDancer, FSGAN, InSwapper, SimSwap) | FS, FR | Не указано на HTML-страницах (таблицы только в PDF) | https://github.com/Disguiser15/DFD-HR , веса на Google Drive |
| 3 | ScaleDF | Scaling Laws for Deepfake Detection | arXiv, октябрь 2025 | https://arxiv.org/abs/2510.16320 | По умолчанию ViT-B (предобучение ImageNet-21K), простая бинарная классификация. Сравнивают ViT-S, M, B, L, H и предобучение CLIP и SigLIP 2 | ScaleDF: 5,8 млн настоящих лиц из 51 набора и 8,8 млн подделок от 102 методов | Свой тест ScaleDF и 6 чужих: DFD, Celeb-DF v2, WildDeepfake, ForgeryNet, DeepFakeFace, DF40 | FS, FR, EFS, FE, TF (21, 20, 24, 18 и 19 методов) | По изображениям: AUC и EER | Данные: https://huggingface.co/datasets/WenhaoWang/ScaleDF (открыто). Код: не указано |
| 4 | Celeb-DF++ (бенчмарк) | Celeb-DF++: A Large-scale Challenging Video DeepFake Benchmark for Generalizable Forensics | arXiv, июль 2025 | https://arxiv.org/abs/2507.18015 | Проверяют 24 готовых детектора (от MesoNet, Xception, EfficientNet-B4 до ForAda и Effort) | FF++ (HQ) | Celeb-DF v1, Celeb-DF v2, Celeb-DF++ (22 метода подделки) | FS, FR, TF | Обе: AUC по кадрам и по видео (32 кадра) | https://github.com/OUC-VAS/Celeb-DF-PP , данные по заявке (форма) |
| 5 | MFFI (бенчмарк) | MFFI: Multi-Dimensional Face Forgery Image Dataset for Real-World Scenarios | ACM MM 2025 | https://arxiv.org/abs/2509.05592 | Xception и три детектора на Xception (SRM, SPSL, RFM), код DeepfakeBench | Обучающая часть MFFI. Для сравнения: DF40-FS и FF++ c23 | Свои Test и Test-D (с ухудшением качества). Чужие: Celeb-DF v1, Celeb-DF v2, DFD, DFDC | FS, FR, EFS, FE, а также сверхразрешение и ручная правка в Photoshop (50 методов) | По изображениям: ACC и AUC | https://github.com/inclusionConf/MFFI (условия скачивания в README не увидел) |
| 6 | HICOM | Seeing Through Deepfakes: A Human-Inspired Framework for Multi-Face Detection | ICCV 2025 | https://arxiv.org/abs/2507.14807 | Несколько модулей признаков (M1 до M4) и языковая модель для объяснений. Единая сеть-основа не указана (ResNet назван только для оценки возраста и пола) | FFIW, OpenForensics, DF-Platter (учат и проверяют на одном и том же наборе). Для переноса: DF-Platter или FFIW | Те же наборы и ManualFake как невиденный | FS, кадры и видео с несколькими лицами | По лицам и по кадрам ("кадр верен, если верно каждое лицо"). На вход идёт последовательность кадров | Не указано |
| 7 | FakeRadar | FakeRadar: Probing Forgery Outliers to Detect Unknown Deepfake Videos | ICCV 2025 | https://arxiv.org/abs/2512.14601 | CLIP ViT-B/16 заморожен, обучаются вставки ST-Adapter. Вход: видеоклипы | FF++ (HQ) | Celeb-DF v2, DFD, DFDC, DFDCP | FS, FR | AUC по видео | Не указано |
| 8 | FakeSTormer | Vulnerability-Aware Spatio-Temporal Learning for Generalizable Deepfake Video Detection | ICCV 2025 | https://arxiv.org/abs/2501.01184 | TimeSformer (переработанный), старт с весов MAE, обучается весь | FF++ c23, только настоящие видео, подделки делают сами (SBV, "самосмешанные видео") | Celeb-DF v2, DFD, DFDCP, DFDC, WildDeepfake, DiffSwap, DF40 | FS, FR | AUC по видео | https://github.com/10Ring/FakeSTormer |
| 9 | BlenD | The Alpha Blending Hypothesis: Compositing Shortcut in Deepfake Detection | arXiv, май 2026 | https://arxiv.org/abs/2605.10334 | PE core L по умолчанию, также CLIP ViT-L/14 и DINOv3 ViT-L/16 | Без настоящих дипфейков: псевдо-подделки SBI из 25 000 настоящих лиц из ScaleDF. Важно: в комментарии ко 2-й версии авторы пишут, что настоящие лица ScaleDF пересекаются с тестами, и готовят версию без ScaleDF | 15 наборов: FF++, Celeb-DF v2, Celeb-DF++, DFDC, FFIW, DFD, DeepSpeak v1.1 и v2.0, FakeAVCeleb, KoDF, DFDM, PolyGlotFake, IDForge, RedFace | FS, FR (подделки с вклейкой лица) | Модель кадровая. Отчёт: AUROC по видео (32 кадра) | Код обещан, ссылки нет |
| 10 | PairCLIP-SWA | PairCLIP-SWA: Similarity-Guided Balancing and Stochastic Weight Averaging for Generalized Deepfake Image Detection with OpenCLIP | arXiv, октябрь 2026 | https://arxiv.org/abs/2610.37874 | OpenCLIP ViT-L/14, блоки размораживают постепенно, веса усредняют по ходу обучения (SWA) | DF-Wild-Cup (IEEE SP Cup 2025: Celeb-DF v1 и v2, FF++, DFD, FaceShifter, UADFV, DFDCP, DFDC в обработке DeepfakeBench). Второй прогон: набор, сделанный из OpenForensics | Проверка "у себя": валидация DF-Wild-Cup и тестовая часть набора из OpenForensics (10 905 изображений) | FS, FR | По изображениям: точность, AUROC, EER | https://github.com/DarkJ0Y/PairCLIP-SWA |
| 11 | NTIRE 2026 (отчёт) | Robust Deepfake Detection, NTIRE 2026 Challenge: Report | Отчёт соревнования NTIRE 2026, arXiv, апрель 2026 | https://arxiv.org/abs/2604.24163 | 1 место (ShallowReal): DINOv3-Large с LoRA (ранг 32) и голова по нескольким токенам. 3 место (AntInternational): ансамбль на DINOv3. У других команд: CLIP ViT-L/14 с LoRA, DINOv3 ViT-B/16 с линейной головой | Организаторы дали 1000 изображений (метод FaceSwap плюс ухудшения качества). Любые открытые наборы разрешены. AntInternational добавляли набор DDL | Закрытые публичный и приватный тесты по 1000 изображений с неизвестными ухудшениями | FS, FR (полного синтеза нет) | По изображениям, AUC | В отчёте общей ссылки на код нет |
| 12 | LOGER | LOGER: Local-Global Ensemble for Robust Deepfake Detection in the Wild | arXiv, апрель 2026, 2 место NTIRE 2026 | https://arxiv.org/abs/2604.03558 | Ансамбль из 5 моделей: DINOv3-H (две), MetaCLIP2-H, DINOv3-L (две, по патчам). Ответы складывают в логитах | 1000 изображений соревнования и выборки из пула около 700 тыс.: HydraFake, FF++, DF40, Celeb-DF, ScaleDF | Валидация NTIRE. Кросс-проверка по протоколу Effort: 5 наборов (названы DFDC, DFDCP, WildDeepfake как отсутствующие в обучении) и 8 методов DF40 | FS, FR (в пуле есть и EFS) | По изображениям (соревнование) и AUC по видео (кросс-проверка) | Не указано |
| 13 | HCMUS-Aqua | Robust Deepfake Detection: Mitigating Spatial Attention Drift via Calibrated Complementary Ensembles | arXiv, апрель 2026, 4 место NTIRE 2026 | https://arxiv.org/abs/2604.25889 | DINOv2-Giant с LoRA (ранг 32) в двух потоках, в третьем добавлен замороженный CLIP-Large | Пул из 14 наборов: FF++, UADFV, Celeb-DF v2, Celeb-DF++ (v3), DFD, DFDC, DFDCP, FaceShifter, DeeperForensics-1.0, DDL, DF40, FFIW, HiDF, RedFace | Тесты NTIRE 2026 | FS, FR | По изображениям, AUC | https://github.com/khoalephanminh/ntire26-deepfake-challenge |
| 14 | DISCERN | Uncertainty-Aware Deepfake Detection via Multi-View Structural Learning | arXiv, июль 2026 | https://arxiv.org/abs/2607.28769 | CLIP ViT-L/14, заморожен кроме LayerNorm, плюс два малых потока (признаки лица и структура) | FF++ c23, пары "настоящее и подделка из одного видео" | Celeb-DF v2, Celeb-DF++ (v3), DFDC, DFDCP, DFD | FS, FR | Обе: AUC по кадрам и по видео (32 кадра). Дополнительно: калибровка уверенности (ECE) | Не указано |
| 15 | RedFace (бенчмарк) | Towards Real-World Deepfake Detection: A Diverse In-the-wild Dataset of Forgery Faces | arXiv, октябрь 2025 | https://arxiv.org/abs/2510.08067 | Проверяют 6 детекторов: Xception, CViT, F3Net, GramNet, DIRE, UFD | Каждый детектор на своём исходном наборе (FF++, DFDC, GenImage, DiFF). Отдельно: обучение на самом RedFace | RedFace: более 60 тыс. изображений и 1000 видео, сделаны на 9 коммерческих онлайн-сервисах | EFS, FS, FE, FR | ACC и AUC. Уровень (кадр или видео) явно не назван | https://github.com/kikyou-220/RedFace , данные открыты (Google Drive, Baidu) |
| 16 | MARS | MARS: Multiscale Appearance-Residual Streams for Video Forgery Detection | arXiv, ноябрь 2026 | https://arxiv.org/abs/2611.12508 | Perception Encoder (PE-Core-L) заморожен. Два пути: разности признаков между кадрами и масштабами, и "смысловой" путь с настройкой нормализаций | FF++ c23 и GTA-V | Celeb-DF v2, DeepFake-TIMIT, HiFiFace, UADFV, GenVideo, DF26 | FS, FR и полностью сгенерированные видео | AUROC по видео. На вход нужен клип, не один кадр | https://github.com/VectorInstitute/mars , веса: huggingface.co/vector-institute/mars |
| 17 | SGSI | Segmentation-Guided Spatial Indexing for Generalizable and Explainable Deepfake Detection | arXiv, май 2026 | https://arxiv.org/abs/2606.00098 | DINOv3 ViT-L/16 заморожен (признаки 20-го блока) и замороженный разборщик лица FaRL. Обучается только линейный классификатор на токенах области рта | FF++ c23 (15 кадров на видео) | Celeb-DF v2, DFD | FS, FR | Вероятности по кадрам усредняют до видео | Не указано |
| 18 | DBCF | DBCF: Dual-Branch Complementary Fusion of Foundation Models for Generalized Deepfake Detection | arXiv, сентябрь 2026 | https://arxiv.org/abs/2609.34720 | CLIP ViT-L/14-336 (общий смысл) и DINOv3 ViT-L/16 (мелкие детали), модуль слияния. Что именно обучается: не выписано | FF++ c23 | Celeb-DF v2, DFDC, DFDCP. Пять методов подмены из DF40 | FS, FR (и опыт с защитой от предъявления фото, FAS) | Обе: AUC по кадрам и по видео | Не указано |
| 19 | DFF-Adapter | Fine-Grained DINO Tuning with Dual Supervision for Face Forgery Detection | AAAI 2026 | https://arxiv.org/abs/2511.12107 | DINOv2-Large с регистрами заморожен, обучаются вставки DFF-Adapter (эксперты LoRA, ранг 16). Вторая задача: угадать тип подделки | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFDCP, DFDC, DF40 (включая полный синтез: StyleGAN3, DiT, PixArt и др.) | FS, FR, EFS | AUC по видео (среднее по кадрам) | Не указано |
| 20 | Veritas | Veritas: Generalizable Deepfake Detection via Pattern-Aware Reasoning | ICLR 2026 (Oral) | https://arxiv.org/abs/2508.21048 | Мультимодальная языковая модель InternVL3-8B, дообучение LoRA (ранг 128), затем обучение с подкреплением | Свой набор HydraFake, обучающая часть 48 тыс. изображений (настоящие из 5 наборов, подделки из FF++, DF40, FFIW и свои) | HydraFake, четыре уровня: "свой" домен, новые модели, новые типы подделки, новые домены (VFHQ, UADFV, FFIW). Также AIGIBench | FS, FR, EFS, FE, персонализация, перекраска света | По изображениям, точность (Acc) | https://github.com/EricTan7/Veritas , модель и данные на ModelScope, тестовая часть по форме |
| 21 | VIPGuard | Guard Me If You Know Me: Protecting Specific Face-Identity from Deepfakes | NeurIPS 2025 | https://arxiv.org/abs/2505.19582 | Мультимодальная языковая модель Qwen-2.5-VL-7B и готовые модели распознавания лиц. Три этапа дообучения. Нужен эталонный снимок человека | Свой набор VIPBench (описания лиц и пары "тот же или другой человек") | VIPEval (22 личности, 7 методов подмены и 7 методов полного синтеза). Также Celeb-DF и часть DF40 с одним эталонным фото | FS, EFS | По кадрам: AUC и EER | https://github.com/KQL11/VIPGuard |
| 22 | WMamba | WMamba: Wavelet-based Mamba for Face Forgery Detection | ACM MM 2025 | https://arxiv.org/abs/2501.09617 | VMamba-S (предобучение ImageNet-1K) с вейвлет-модулями | FF++, только настоящие видео, подделки делают сами (SBI). Версия сжатия: не выписано | Celeb-DF v2, DFDC, DFDCP, FFIW | FS, FR | Модель кадровая. Отчёт: AUC по видео | Не указано |
| 23 | VLAForge | Unleashing Vision-Language Semantics for Deepfake Video Detection | CVPR 2026 | https://arxiv.org/abs/2603.24454 | OpenCLIP ViT-L/14, зрительная и текстовая части заморожены. Обучается малый ForgePerceiver (ViT-tiny с нуля) | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFDC, DFD. Полный синтез из DF40 (5 генераторов на базе Celeb-DF v2) | FS, FR, EFS | Обе: AUROC по кадрам и по видео | https://github.com/mala-lab/VLAForge |
| 24 | TSRL | Tutor-Student Reinforcement Learning: A Dynamic Curriculum for Robust Deepfake Detection | CVPR 2026 | https://arxiv.org/abs/2603.24139 | Это способ обучения, а не сеть: надстройка над готовыми детекторами DeepfakeBench (IID, CLIP, CORE, UCF, ProDet, Effort) | FF++ c23 | Celeb-DF v2, DFD, DFDC, DFDCP. Восемь методов подмены из DF40 | FS, FR | AUC по видео | https://github.com/wannac1/TSRL |
| 25 | R2M | R^2M: Real-Aware Residual Model Merging for Robust and Generalizable Deepfake Detection | ECCV 2026 | https://arxiv.org/abs/2509.24367 | CLIP ViT-L/14. Три модели-специалиста (FS, FR, EFS) сливают в одну | DF40 (24 метода, по 8 на тип), сжатие c23 | DF40, три протокола: тот же домен FF, домен Celeb-DF, невиденные методы (DeepFaceLab, HeyGen, Midjourney, WhichFaceIsReal, StarGAN, StarGAN v2, StyleCLIP, CollabDiff) | FS, FR, EFS, FE | Не указано (берут 8 кадров на клип, метрика AUC) | Не указано |
| 26 | muFlow | µFlow: Leveraging Average Images for Improving Generalisation of Deepfake Faces Detectors | ECCV 2026 | https://arxiv.org/abs/2606.30528 | ResNet50 (ImageNet-1K) заморожен, обучается только нормализующий поток. Подход "знаю только настоящие" | Только настоящие лица FFHQ | Настоящие из CelebA-HQ и подделки невиденных генераторов из набора WILD | EFS (GAN и диффузия) | По изображениям: acc, auc, ap | Не указано |
| 27 | DiCoME | Divide and Conquer: Reliable Multi-View Evidential Learning for Deepfake Detection | ICML 2026 | https://arxiv.org/abs/2606.01885 | CLIP ViT-L/14 заморожен, LoRA (ранг 8) в слоях внимания. В абляции ViT-B/16 и DINOv2 хуже | FF++ c23 | Celeb-DF v2, DFD, DFDC, DeeperForensics, WildDeepfake, Celeb-DF++ (v3) | FS, FR | AUC по видео | https://github.com/kxl0825/DiCoME |
| 28 | TwinD | TwinD: Generalizing Deepfake Detection from Blending to Entire Face Synthesis | arXiv, ноябрь 2026 | https://arxiv.org/abs/2611.25935 | PE core L, LoRA и линейная голова | Настоящие кадры FF++ (5 739) и Casual Conversations v2 (1 913). Подделки: 4 метода FF++ и "близнецы": реконструкции автоэнкодером и вклейки-пятна. Версия сжатия FF++: не выписано | 19 наборов. С вклейкой: DFD, FaceShifter, Celeb-DF v2, FFIW, FakeAVCeleb, DFDM, PolyGlotFake, IDForge, DeepSpeak v1.1, HiDF. Полный синтез: TalkingHeadBench, OmniFake, DigiFakeAV, MintVid, DF26. Смешанные: Celeb-DF++, DeepSpeak v2.0, RedFace, HydraFake | FS, FR, EFS | Модель кадровая. Отчёт: AUROC по видео | https://github.com/yermandy/TwinD , веса: huggingface.co/yermandy/TwinD , обучающий набор там же (доступ после принятия условий) |
| 29 | GazeCLIP | GazeCLIP: Gaze-Guided CLIP with Adaptive-Enhanced Fine-Grained Language Prompt for Deepfake Attribution and Detection | IEEE TIFS 2026 | https://arxiv.org/abs/2603.29295 | CLIP (зрительная и текстовая части заморожены), LoRA (ранг 8) и модуль взгляда. Вариант ViT: не выписано | Свой набор из GenFace, DF40, CelebA-HQ, Celeb-DF++, FFHQ | Свой тест с невиденными генераторами. Чужие: WildDeepfake, Celeb-DF, DFDC | EFS, FE, FR, TF, FS | По изображениям: ACC и AUC | https://github.com/Jenine-321/GazeCLIP |
| 30 | LAA-X | LAA-X: Unified Localized Artifact Attention for Quality-Agnostic and Generalizable Face Forgery Detection | arXiv, апрель 2026 (журнальная версия LAA-Net, CVPR 2024, журнал не назван) | https://arxiv.org/abs/2604.04086 | Два варианта: LAA-Net на EfficientNet-B4 и LAA-Former на обычном ViT (S и B) | FF++, только настоящие кадры, подделки делают сами. Версия сжатия: не выписано | Celeb-DF v2, DFD, DFDC, DFDCP, WildDeepfake, DiffSwap (диффузионная подмена), DF40 | FS, FR | Обе: AUC по видео, для Celeb-DF v2, DFDCP и DiffSwap также по кадрам | https://github.com/10Ring/LAA-Net , https://github.com/10Ring/LAA-Former |

## Подсчёты по выборке (30 работ)

### 1. На чём обучают

| Набор для обучения | Сколько работ | Какие |
|---|---|---|
| FF++ c23 (или HQ) как основной набор | 12 | 1, 4, 7, 8, 14, 16, 17, 18, 19, 23, 24, 27 |
| FF++, версия сжатия на открытых страницах не видна | 4 | 2, 22, 28, 30 |
| Итого FF++ как основа | 16 из 30 | |
| FF++ как часть большого пула или один из вариантов | 6 | 5 (вариант), 10, 12, 13, 15 (часть детекторов), 20 (внутри HydraFake) |
| DF40 как основной набор | 1 | 25 |
| DF40 как часть пула или вариант | 5 | 5 (DF40-FS), 12, 13, 20, 29 |
| ScaleDF | 3 | 3 (целиком), 9 (только настоящие лица), 12 (в пуле) |
| Celeb-DF++ в обучении | 2 | 13 (в пуле), 29 (как источник). В работе 1 только для валидации |
| Свой новый набор | 7 | 3 (ScaleDF), 5 (MFFI), 11 (данные NTIRE), 15 (RedFace), 20 (HydraFake), 21 (VIPBench), 29 |
| Сборные пулы из многих наборов | 4 | 10 (8 наборов), 11 (любые открытые), 12 (5 источников), 13 (14 наборов) |
| Только настоящие лица плюс самодельные подделки или вообще без подделок | 5 | 8, 22, 30 (настоящие из FF++), 9 (настоящие из ScaleDF), 26 (FFHQ) |
| Другое | 4 | 6 (FFIW, OpenForensics, DF-Platter), 10 (второй прогон на наборе из OpenForensics), 16 (добавлен GTA-V), 28 (добавлен Casual Conversations v2) |

### 2. На чём проверяют

| Набор для проверки | Сколько работ | Какие |
|---|---|---|
| Celeb-DF v2 | 19 (и ещё 2 пишут "Celeb-DF" без версии: 21, 29) | 1, 2, 3, 4, 5, 7, 8, 9, 14, 16, 17, 18, 19, 22, 23, 24, 27, 28, 30 |
| DFDC | 16 | 1, 2, 5, 7, 8, 9, 12, 14, 18, 19, 22, 23, 24, 27, 29, 30 |
| DFD | 14 | 1, 2, 3, 5, 7, 8, 9, 14, 17, 23, 24, 27, 28, 30 |
| DF40 (части) | 11 | 2, 3, 8, 12, 18, 19, 21, 23, 24, 25, 30 |
| DFDCP | 10 | 2, 7, 8, 12, 14, 18, 19, 22, 24, 30 |
| WildDeepfake | 7 | 2, 3, 8, 12, 27, 29, 30 |
| Celeb-DF++ (v3) | 6 | 1, 4, 9, 14, 27, 28 |
| FFIW | 6 | 1, 2, 9, 22, 28 и 6 (там "у себя") |
| Celeb-DF v1 | 4 | 4, 5, 19, 23 |
| DeepSpeak, FakeAVCeleb, DFDM, PolyGlotFake, IDForge | по 3 | 1, 9, 28 |
| RedFace | 3 | 9, 15, 28 |
| Тесты NTIRE 2026 | 3 | 11, 12, 13 |
| DeeperForensics | 2 | 2, 27 |
| DiffSwap | 2 | 8, 30 |
| FaceShifter (отдельно) | 2 | 2, 28 |
| HydraFake | 2 | 20, 28 |
| KoDF | 2 | 1, 9 |
| DF26 | 2 | 16, 28 |
| OpenForensics | 2 | 6, 10 (обе проверяют "у себя", не перенос) |
| По одному разу | | ForgeryNet, DeepFakeFace (3); UADFV, DeepFake-TIMIT, HiFiFace, GenVideo (16); HiDF, TalkingHeadBench, OmniFake, DigiFakeAV, MintVid (28); DF-Platter, ManualFake (6); CelebA-HQ и WILD (26); AIGIBench (20); VIPEval (21); MFFI Test (5) |
| Deepfake-Eval-2024 | 0 | ни в одной из прочитанных страниц |

Уровень оценки:
- только по видео (чаще всего среднее по кадрам): 11 работ (1, 7, 8, 9, 16, 17, 19, 22, 24, 27, 28);
- и по кадрам, и по видео: 6 работ (4, 12, 14, 18, 23, 30);
- только по изображениям: 10 работ (3, 5, 10, 11, 13, 15, 20, 21, 26, 29);
- особый случай или не видно: 3 работы (2, 6, 25).

### 3. Сети-основы (одна работа может попасть в несколько строк)

| Сеть | Сколько работ | Какие |
|---|---|---|
| CLIP ViT-L/14 (OpenAI или OpenCLIP, включая 336) | 11 | 1, 2, 9 (вариант), 10, 11 (часть команд), 13 (один поток), 14, 18, 23, 25, 27 |
| DINOv3 (ViT-B, L, H) | 6 | 1, 9 (вариант), 11 (победитель), 12, 17, 18 |
| Perception Encoder (PE core L) | 4 | 1, 9, 16, 28 |
| DINOv2 | 2 | 13 (Giant), 19 (Large с регистрами) |
| Мультимодальные языковые модели (MLLM) | 2 | 20 (InternVL3-8B), 21 (Qwen-2.5-VL-7B) |
| Обычный ViT (ImageNet или MAE), включая TimeSformer | 3 | 3 (ViT-B), 8 (TimeSformer), 30 (LAA-Former) |
| Xception | 3 | 4, 5, 15 (только как базовые детекторы в работах о наборах данных) |
| EfficientNet-B4 | 2 | 30 (LAA-Net), 4 (базовый детектор) |
| CLIP ViT-B/16 | 1 | 7 |
| CLIP без указанного размера | 1 | 29 |
| MetaCLIP2-H | 1 | 12 |
| ResNet-50 | 1 | 26 |
| VMamba-S | 1 | 22 |
| Swin | 0 | как своя основа не встретился |
| Не сеть, а способ обучения, или основа не названа | 2 | 24, 6 |

Как дообучают большие сети: только LayerNorm (1, 14, 16), LoRA (11, 13, 19, 20, 27, 28, 29), линейная голова или малый модуль на замороженной сети (17, 26), адаптеры (7), маршрутизация по слоям и токенам (2).

### 4. OpenForensics

Встречается в 3 работах из 30, и ни разу как набор для проверки переноса на чужие данные:
- HICOM (№ 6): обучение и проверка на самом OpenForensics, задача: несколько лиц в кадре;
- PairCLIP-SWA (№ 10): набор, сделанный из OpenForensics, со своим делением на части. На нём показано, что выбор чекпойнта по валидации может обмануть: 98,43% на валидации и 88,85% на отложенной части;
- Celeb-DF++ (№ 4): только упоминание в таблице существующих наборов.

В "обобщающих" детекторах 2025 и 2026 годов (GenD, DFD-HR, BlenD, TwinD, DiCoME и другие) OpenForensics не используется вовсе.

### 5. Доступ к наборам

Проверено в этой сессии по страницам:
- ScaleDF: открыт на Hugging Face, без заявки, лицензия CC BY-NC-SA 4.0.
- RedFace: открыт, ссылки на Google Drive и Baidu прямо в README.
- Celeb-DF++: по заявке (форма, одобрение авторов), только для науки.
- DF40: скачивание через Google-форму (ссылка "Download DF40" в README).
- HydraFake: обучающие файлы на ModelScope, тестовая часть через Google-форму.
- Обучающий набор TwinD: Hugging Face, доступ после принятия условий.
- Тесты NTIRE 2026: закрыты (метки не выдаются, приватный тест у организаторов).
- MFFI: репозиторий есть, условия скачивания в README не увидел.
- GenD: авторы выложили готовые обработанные наборы на Hugging Face (yermandy/GenD), условия доступа не проверял.

По общим сведениям, в этой сессии не проверял:
- FF++, Celeb-DF v2, DeeperForensics, FFIW, DFD: по заявке (форма).
- DFDC и DFDCP: нужен аккаунт и согласие с условиями.
- WildDeepfake: по заявке.
- OpenForensics: свободно (Zenodo).
- FFHQ, CelebA-HQ: свободно.

### 6. Что изменилось в 2026 году по сравнению с 2024 и 2025

1. Сеть-основа: от CLIP ViT-L/14 к DINOv3 и Perception Encoder. В 2025 году почти все сильные методы стояли на CLIP ViT-L/14 (в таблице GenD так помечены ForAda и Effort). В 2026 году GenD дал три равноправных варианта (CLIP, PE, DINOv3), BlenD, TwinD и MARS по умолчанию берут PE core L, победитель NTIRE 2026 взял DINOv3-Large с LoRA, LOGER: DINOv3-H и MetaCLIP2-H, DBCF: CLIP вместе с DINOv3. CLIP не исчез (DFD-HR, VLAForge, DiCoME, DISCERN), но перестал быть единственным выбором.
2. Дообучение стало проще, а не сложнее. GenD учит 0,03% весов (только LayerNorm), TwinD и победитель NTIRE: LoRA, SGSI: одна линейная голова на замороженном DINOv3. Сложные модули остались (DFD-HR, DBCF), но авторы GenD прямо показывают, что простая настройка их обгоняет.
3. Данные: уход от "только FF++". Три пути: (а) масштаб: ScaleDF (14 млн изображений, 102 метода) и вывод, что ошибка падает по степенному закону от числа доменов и методов, а тип предобучения при таком объёме почти не важен; (б) сборные пулы: LOGER (700 тыс. из 5 наборов), HCMUS-Aqua (14 наборов), HydraFake у Veritas; (в) обучение без настоящих дипфейков: BlenD (SBI на настоящих лицах ScaleDF), TwinD ("близнецы"), muFlow (только FFHQ). При этом FF++ c23 всё ещё основа в 16 работах из 30.
4. Проверка стала шире и новее. Вместо 4 или 5 классических наборов (Celeb-DF v2, DFDC, DFDCP, DFD) появились списки из 14 (GenD), 15 (BlenD) и 19 (TwinD) наборов, куда входят наборы 2024 до 2026 годов: Celeb-DF++, DeepSpeak, RedFace, HydraFake, HiDF, DF26. TwinD считает отдельно "подделки с вклейкой" и "полный синтез" и показывает, что детекторы, обученные на FF++, на полном синтезе не поднимаются выше 78,1% среднего AUROC.
5. Появились вопросы к самому протоколу. BlenD: гипотеза, что детекторы, обученные на FF++, просто ищут шов вклейки (и сами авторы отозвали часть результатов из-за пересечения обучающих и тестовых лиц). GenD: валидация FF++ бесполезна, нужна своя; важно учить на парах "настоящее и подделка из одного видео". PairCLIP-SWA: лучший по валидации чекпойнт может быть худшим на тесте. DISCERN: кроме AUC меряют калибровку уверенности. NTIRE 2026: оценка на скрытом тесте с неизвестными ухудшениями качества.
6. Мультимодальные языковые модели дошли до главных площадок, но со своими правилами. Veritas (ICLR 2026, Oral) и VIPGuard (NeurIPS 2025) работают по одному изображению, меряют точность (Acc), а не AUC по видео, и проверяются на собственных наборах. Напрямую с "классическими" числами на Celeb-DF v2 их сравнить трудно.

## Ответ про "MARS"

Метод с таким названием существует: "MARS: Multiscale Appearance-Residual Streams for Video Forgery Detection", arXiv 2611.12508, 9 ноября 2026 года, авторы Ahmed Y. Radwan и Shaina Raza (Vector Institute). Он в таблице под № 16. Важно для проекта: это детектор по видеоклипу, а не по одному фото. Основа: замороженный Perception Encoder (PE-Core-L). Обучение: FF++ c23 и GTA-V. Код: https://github.com/VectorInstitute/mars .

Похожие по названию работы, которые легко спутать:
- MARE: "Multimodal Alignment and Reinforcement for Explainable Deepfake Detection via Vision-Language Models", arXiv 2601.20433 (видел в выдаче поиска, страницу не разбирал);
- FMSD (arXiv 2601.01041): слои с маскированием и разложение на подпространства (видел в выдаче поиска, страницу не разбирал).

## Что не удалось проверить

- DFD-HR (№ 2): полный текст есть только в PDF на CVF, PDF я не скачивал. Поэтому версия сжатия FF++, уровень оценки и числа взяты не из статьи, а со страницы CVF (аннотация), страницы проекта и README репозитория.
- BlenD (№ 9): HTML есть только для 1-й версии, её и читал. Во 2-й версии авторы сообщают о пересечении настоящих лиц ScaleDF с тестами и обещают новую версию без ScaleDF. Числа из этой работы лучше не цитировать, пока не выйдет исправление.
- GenD (№ 1): в аннотации 14 наборов, в тексте я выписал 12 и FF++. Полный список в таблице 1 статьи.
- LOGER (№ 12): точный список 5 наборов кросс-проверки не выписал (сказано, что протокол как у Effort).
- HICOM (№ 6): сеть-основа на странице не найдена.
- WMamba, LAA-X, TwinD: версию сжатия FF++ не выписал.
- Для строк с "не указано" в колонке кода: ссылки на репозиторий на открытых страницах я не нашёл. Возможно, код появился позже.
- FreqDebias (CVPR 2025) пропущен по условию задачи (относится к первой половине).
- Deepfake-Eval-2024: не встретился ни в одной из 30 работ как набор для проверки.
- Отдельного детектора, заточенного именно под диффузионную подмену лица (InstantID, FaceFusion и подобные), я не нашёл. Что есть: DiffSwap как тестовый набор у FakeSTormer (№ 8) и LAA-X (№ 30); FaceFusion и InstantID как генераторы внутри ScaleDF и MFFI; FaceFusion упомянут в Celeb-DF++, BlenD и VIPGuard; RedFace собран на коммерческих сервисах; VIPBench содержит 7 новых методов подмены. Работа MFVLR (arXiv 2605.10071) посвящена диффузионным подделкам лица на наборе GenFace (включая подмену), но я её подробно не разбирал.
- Эталонные (identity-based) методы: в таблицу вошёл только VIPGuard (№ 21). Видел, но не разбирал: CUPID (arXiv 2606.20302) и MOTIF (arXiv 2610.09830), оба для видео конкретного человека; SELFI (arXiv 2506.17592, июнь 2025, площадка не подтверждена).
- Площадки для работ, помеченных "arXiv": о принятии на конференцию на странице arXiv ничего не сказано.
- Статус доступа к старым наборам (FF++, Celeb-DF v2, DFDC и другие) дан по общим сведениям, страницы в этой сессии не открывал.

## Просмотрено, но в таблицу и подсчёты не вошло (чтобы уложиться в 30)

- DevFD, NeurIPS 2025, arXiv 2509.19230: ViT-B/16, обучение по очереди на новых типах подделок (FF++, DFDCP, DFD, Celeb-DF v2). Другой протокол: "не забывать старое".
- DeepShield, ICCV 2025, arXiv 2510.25237: CLIP ViT-B/16, клипы по 12 кадров, FF++ (HQ), проверка на Celeb-DF v2, DFDC, DFDCP, DFD, AUC по видео. Код: github.com/lijichang/DeepShield.
- PRPO, ICML 2026, arXiv 2509.26272: LLaVA-7B с замороженным CLIP ConvNeXt, свой набор из DF40 (150 тыс. изображений, 5 доменов). Код: github.com/tuanrpt/PRPO.
- "Cross-Domain Generalization Limits of Vision Foundation Models in Facial Deepfake Detection", arXiv 2605.24965: линейные головы на замороженных RoPE-ViT, DINOv3, C-RADIOv4-H, проверка на DF40. Вывод: полный синтез ловится хорошо, локальная правка (CollabDiff) плохо. Код: github.com/mribrahim/deepfake.
- "A Sanity Check for Multi-In-Domain Face Forgery Detection in the Real World", arXiv 2512.04837: обучение сразу на многих наборах (Celeb-DF v2, DFDCP, FF++, WildDeepfake, DiffusionFace, DF40, Celeb-DF++). Наблюдение: AUC высокий, а точность по одному изображению низкая.
