# Обзор, часть 1: детекция поддельных лиц по кадру (якоря 2019-2023 и работы 2024, первая половина 2025)

Дата сборки: 29 ноября 2026. Всего работ: 36 (6 якорей и 30 работ 2024-2025).

Как собрано. Для каждой работы я открыл страницу arXiv (abs и полный текст html) и сверил название. Площадку сверял по официальным спискам (CVF Open Access, NeurIPS Proceedings, PMLR, ECVA, сайт AAAI) или по README репозитория авторов. Репозитории с кодом открывал по ссылке. Если чего-то на открытой странице не видно, так и написано: "не указано".

Сокращения типов подделки: FS: подмена лица (face swap); FR: перенос мимики (reenactment); EFS: полный синтез лица; FE: правка лица.
Сжатие FF++: c23 = HQ (лёгкое), c40 = LQ (сильное), raw: без сжатия.

## Таблица

| № | Короткое имя | Полное название | Площадка, год | URL | Сеть-основа и что обучается | На чём обучают | На чём проверяют (чужие наборы) | Типы подделки | Оценка по кадрам или по видео | Код и веса |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | FF++ | FaceForensics++: Learning to Detect Manipulated Facial Images | ICCV 2019 | https://arxiv.org/abs/1901.08971 | Сравнивают несколько сетей, лучшая: XceptionNet (обучается целиком) | FF++ (свой набор), все три степени сжатия: raw, HQ (c23), LQ (c40) | Только свой набор FF++ (чужих наборов нет) | FS (DeepFakes, FaceSwap), FR (Face2Face, NeuralTextures) | По кадрам ("per-frame binary classification") | https://github.com/ondyari/FaceForensics (данные по форме, там же модели) |
| 2 | Face X-ray | Face X-ray for More General Face Forgery Detection | CVPR 2020 | https://arxiv.org/abs/1912.13458 | HRNet (обучается целиком), выход: карта границы склейки | FF++ и набор BI: склейки из настоящих кадров FF++ (степень сжатия на странице не найдена) | Невиданные методы FF++, DFD, DFDC (первая версия, то есть preview), Celeb-DF (408 настоящих и 795 поддельных видео, это v1) | FS и FR, всё, где есть склейка лица с фоном | По кадрам (вход: одно изображение), прямо не названо | Официального кода на странице нет; повторная реализация: https://github.com/SCLBD/DeepfakeBench (facexray_detector.py) |
| 3 | F3-Net | Thinking in Frequency: Face Forgery Detection by Mining Frequency-aware Clues | ECCV 2020 | https://arxiv.org/abs/2007.09355 | Две ветви Xception (ImageNet), обучаются целиком | FF++ (LQ, HQ, RAW) | Только FF++ (чужих наборов на странице нет) | FS, FR (четыре метода FF++) | По кадрам, точность усредняют по кадрам видео | Официального кода на странице нет; повторная реализация: https://github.com/SCLBD/DeepfakeBench (f3net_detector.py) |
| 4 | SBI | Detecting Deepfakes with Self-Blended Images | CVPR 2022 | https://arxiv.org/abs/2204.08376 | EfficientNet-B4 (ImageNet), обучается целиком | Только настоящие видео FF++ плюс псевдофейки (лицо склеено само с собой); сжатие на странице статьи не названо, в README есть веса для raw и c23 | Celeb-DF v2, DFD, DFDC, DFDCP, FFIW (в приложении ещё FaceShifter и DeeperForensics) | FS (артефакты склейки); на FF++ проверяют и FR | По видео (оценки кадров усредняют) | https://github.com/mapooon/SelfBlendedImages (код и веса) |
| 5 | UCF | UCF: Uncovering Common Features for Generalizable Deepfake Detection | ICCV 2023 | https://arxiv.org/abs/2304.13949 | Xception (изменённый, ImageNet) как кодировщик плюс декодер, обучается целиком | FF++ HQ (c23) | Celeb-DF (версия не указана), DFDC, DFD | FS, FR | Не указано на открытой странице (метрика AUC) | https://github.com/SCLBD/DeepfakeBench (ucf_detector.py, тот же коллектив; веса в релизах) |
| 6 | DeepfakeBench | DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection | NeurIPS 2023 (Datasets and Benchmarks) | https://arxiv.org/abs/2307.01426 | Бенчмарк: 15 детекторов; основы Xception, ResNet-34, EfficientNet-B4 и др. | FF++ c23 (основной режим) | Celeb-DF v1, Celeb-DF v2, DFD, DFDC, DFDCP, UADFV, FaceShifter, DeeperForensics-1.0 | FS, FR | По кадрам (frame-level AUC) | https://github.com/SCLBD/DeepfakeBench (код, веса, готовые обработанные данные) |
| 7 | LSDA | Transcending Forgery Specificity with Latent Space Augmentation for Generalizable Deepfake Detection | CVPR 2024 | https://arxiv.org/abs/2311.11278 | EfficientNet-B4 (итоговая сеть-ученик), обучается целиком; при обучении есть вспомогательные кодировщики | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFD, DFDC, DFDCP | FS, FR | По кадрам (основная таблица), есть таблица по видео | https://github.com/SCLBD/DeepfakeBench (lsda_detector.py); веса именно LSDA не проверены |
| 8 | LAA-Net | LAA-Net: Localized Artifact Attention Network for Quality-Agnostic and Generalizable Deepfake Detection | CVPR 2024 | https://arxiv.org/abs/2401.13856 | EfficientNet-B4 плюс своя пирамида признаков E-FPN, обучается целиком | Только настоящие кадры FF++ плюс псевдофейки (BI или SBI); степень сжатия прямо не названа | Celeb-DF v2, DFD, DFDC, WildDeepfake | FS (артефакты склейки) | По видео (video-level AUC) | https://github.com/10Ring/LAA-Net (код и веса) |
| 9 | PG-FDD (fairness) | Preserving Fairness Generalization in Deepfake Detection | CVPR 2024 | https://arxiv.org/abs/2402.17229 | Xception, обучается целиком | FF++ (пять методов, включая FaceShifter) с разметкой пола и расы; сжатие не указано | DFD, DFDC, Celeb-DF (версия не указана) | FS, FR | Не указано прямо (работают с изображениями, AUC и метрики справедливости) | https://github.com/Purdue-M2/Fairness-Generalization (код; веса детектора не проверены) |
| 10 | ProDet | Can We Leave Deepfake Data Behind in Training Deepfake Detector? | NeurIPS 2024 | https://arxiv.org/abs/2408.17052 | EfficientNet-B4, обучается целиком | FF++ HQ (c23): настоящие, подделки и псевдофейки из настоящих кадров FF++ | Celeb-DF v1, Celeb-DF v2, DFDCP, DFDC (в приложении ещё наборы, не разбирал) | FS, FR | По кадрам (в приложении есть сравнение по видео) | https://github.com/beautyremain/ProDet (код и лучший чекпойнт) |
| 11 | DF40 | DF40: Toward Next-Generation Deepfake Detection | NeurIPS 2024 (Datasets and Benchmarks) | https://arxiv.org/abs/2406.13495 | Набор данных и бенчмарк: Xception, SRM, SPSL, RECCE, RFM (все на Xception), SBI, CLIP-base, CLIP-large, I3D (видео) | DF40 (свой, часть в домене FF++), а также FF++ (c23 по умолчанию) | DF40 в домене Celeb-DF, 9 методов "только для теста" (неизвестный домен), перекрёстно FF++ и Celeb-DF | FS, FR, EFS, FE (40 методов) | По кадрам (для I3D по видео) | https://github.com/YZY-stack/DF40 (данные, код, чекпойнты) |
| 12 | FreqBlender | FreqBlender: Enhancing DeepFake Detection by Blending Frequency Knowledge | NeurIPS 2024 | https://arxiv.org/abs/2404.13872 | EfficientNet-B4 как детектор, обучается целиком; отдельная сеть FPNet делит частоты | Настоящие кадры FF++ плюс псевдофейки (SBI и смешивание частот); сравнивают варианты raw и c23 | Celeb-DF (версия не указана), DFDC, DFDCP, FFIW | FS (авторы сами пишут, что полный синтез и правка не проверены) | Прямо не названо; настройки взяты из SBI (там по видео) | Не указано на странице |
| 13 | DiffusionFake | DiffusionFake: Enhancing Generalization in Deepfake Detection via Guided Stable Diffusion | NeurIPS 2024 | https://arxiv.org/abs/2410.04372 | EfficientNet-B4 или ViT-B (обучаются целиком); замороженный Stable Diffusion 1.5 нужен только при обучении | FF++ HQ (c23) | Celeb-DF (версия не указана), WildDeepfake, DFDCP, DFD, DiffSwap | FS, FR; в тесте есть диффузионная подмена лица | По кадрам | https://github.com/skJack/DiffusionFake (код; готовые веса детектора не проверены) |
| 14 | CLIPping | CLIPping the Deception: Adapting Vision-Language Models for Universal Deepfake Detection | ICMR 2024 | https://arxiv.org/abs/2402.12927 | CLIP ViT-Large; сравнивают 4 способа: подбор подсказок (CoOp, лучший, CLIP заморожен), адаптер, линейная голова, полное дообучение | ProGAN (200 тыс. картинок из набора Wang et al. 2020) | 21 набор картинок от GAN, диффузионных и коммерческих генераторов (не только лица) | EFS (в основном не лица; это общий детектор картинок) | По изображениям | https://github.com/sohailahmedkhan/CLIPping-the-Deception (код и веса) |
| 15 | CFM | Beyond the Prior Forgery Knowledge: Mining Critical Clues for General Face Forgery Detection | IEEE TIFS 2024 (том 19) | https://arxiv.org/abs/2304.12489 | EfficientNet-B4 (ImageNet), обучается целиком | FF++ C23 (и отдельно C40) | Celeb-DF (версия не указана), WildDeepfake, DFDC, DFD, DeeperForensics-1.0 | FS, FR | По кадрам по умолчанию, есть и по видео | https://github.com/LoveSiameseCat/CFM (модель и веса; кода обучения нет) |
| 16 | CDFA | Fake It till You Make It: Curricular Dynamic Forgery Augmentations towards General Deepfake Detection | ECCV 2024 | https://arxiv.org/abs/2409.14444 | Swin Transformer V2-Base (ImageNet), обучается целиком | FF++ HQ (c23) | Celeb-DF v2, DFDCP, DFDC, WildDeepfake | FS, FR | И по кадрам, и по видео | Не указано на странице |
| 17 | DD-VQA | Common Sense Reasoning for Deepfake Detection | ECCV 2024 | https://arxiv.org/abs/2402.00126 | BLIP (зрительная часть ViT-B/16), дообучается; признаки добавляют к Xception, HiFi-Net, SBI, RECCE | FF++ с текстовой разметкой DD-VQA (своей); детекторы учат на FF++ c40 | Celeb-DF (версия не указана), WildDeepfake | FS, FR | По изображениям, прямо не названо | https://github.com/Reality-Defender/Research-DD-VQA (README очень короткий, веса не проверены) |
| 18 | DiFF | Diffusion Facial Forgery Detection | ACM MM 2024 | https://arxiv.org/abs/2401.15859 | Набор данных и бенчмарк: Xception, F3-Net, EfficientNet, DIRE; плюс добавка EGR к готовым детекторам | FF++ (сжатие не указано), DiffusionForensics, части DiFF (свой набор) | Четыре части DiFF: T2I, I2I, FS, FE | EFS (текст в картинку, картинка в картинку), FS, FE; всё диффузионное | По изображениям | https://github.com/xaCheng1996/DiFF (ведёт на iLearn-Lab/MM24-DiFF: данные и код) |
| 19 | GenFace | GenFace: A Large-Scale Fine-Grained Face Forgery Benchmark and Cross Appearance-Edge Learning | IEEE TIFS 2024 (том 19) | https://arxiv.org/abs/2402.02003 | Своя сеть CAEL (трансформер: внешний вид плюс края), обучается целиком | GenFace (свой набор); для перекрёстной проверки учат на FF++ (сжатие не указано) | FF++, DFDC, Celeb-DF (версия не указана), DeeperForensics-1.0; внутри GenFace между генераторами | EFS, FE (правка атрибутов), FS; GAN и диффузия | По изображениям | https://github.com/Jenine-321/GenFace (код и ссылка на данные) |
| 20 | FoCus | Learning to Discover Forgery Cues for Face Forgery Detection | IEEE TIFS 2024 | https://arxiv.org/abs/2409.01030 | ViT-Small строит карты подделки; оценочная модель: EfficientNet-B4 плюс FPN | FF++ HQ и LQ | Celeb-DF (версия не указана), WildDeepfake, DFDC, DFDCP | FS, FR | По кадрам | Не указано на странице |
| 21 | MoE-FFD | MoE-FFD: Mixture of Experts for Generalized and Parameter-Efficient Face Forgery Detection | IEEE TDSC 2025 (arXiv 2024) | https://arxiv.org/abs/2404.08452 | ViT-Base (ImageNet-21K) заморожен; обучаются только LoRA и адаптеры со смесью экспертов | FF++ C23 | Celeb-DF v2, WildDeepfake, DFDCP, DFD, DeeperForensics-1.0, DF40 | FS, FR; на DF40 ещё EFS | И по кадрам, и по видео | https://github.com/LoveSiameseCat/MoE-FFD (демо и веса) |
| 22 | RepDFD | Standing on the Shoulders of Giants: Reprogramming Visual-Language Model for General Deepfake Detection | AAAI 2025 | https://arxiv.org/abs/2409.02664 | CLIP ViT-L полностью заморожен; обучается только добавка к входной картинке (0,078 млн параметров) и текстовые подсказки по лицу | FF++ HQ (c23) | Celeb-DF v2, DFDCP, DFDC, WildDeepfake | FS, FR | И по кадрам, и по видео | Не указано на странице |
| 23 | UDD | Exploring Unbiased Deepfake Detection via Token-Level Shuffling and Mixing | AAAI 2025 | https://arxiv.org/abs/2501.04376 | CLIP ViT-B/16 заморожен; обучаются малые добавки типа LoRA (ранг 4) | FF++ c23 | Celeb-DF (версия не указана), DFDCP, DFDC, DFD | FS, FR | И по кадрам, и по видео (по умолчанию по видео) | Не указано на странице; поиск репозиторий не нашёл |
| 24 | ED4 | ED4: Explicit Data-level Debiasing for Deepfake Detection | IEEE TIP 2025 (arXiv 2024) | https://arxiv.org/abs/2408.06779 | Xception (ImageNet), обучается целиком | FF++ HQ (c23) | Celeb-DF v1, Celeb-DF v2, DFD, DFDC, DF40, DiffusionFace | FS, FR; в тестах ещё EFS и FE | По кадрам | https://github.com/beautyremain/ED4 (код; веса не проверены) |
| 25 | Forensics Adapter | Forensics Adapter: Unleashing CLIP for Generalizable Face Forgery Detection (на CVPR: "Adapting CLIP for...") | CVPR 2025 (расширенная версия: TPAMI 2026) | https://arxiv.org/abs/2411.19715 | CLIP ViT-L/14 заморожен; обучается лёгкий адаптер и немного слоёв | FF++ c23 | Celeb-DF v1, Celeb-DF v2, DFDC, DFDCP, DFD, WildDeepfake | FS, FR | И по кадрам, и по видео | https://github.com/OUC-VAS/ForensicsAdapter (код и веса) |
| 26 | Effort | Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection | ICML 2025 | https://arxiv.org/abs/2411.15633 | CLIP ViT-L/14; веса раскладывают через SVD: главные компоненты заморожены, обучается остаток | FF++ c23 (лица); ProGAN (общие картинки) | Celeb-DF v2, DFD, DFDC, DFDCP, DeeperForensics-1.0, WildDeepfake, FFIW; 8 методов подмены из DF40; UniversalFakeDetect, GenImage | FS, FR, EFS | По видео (для лиц) | https://github.com/YZY-stack/Effort-AIGI-Detection (код и чекпойнты) |
| 27 | FSFM | FSFM: A Generalizable Face Security Foundation Model via Self-Supervised Facial Representation Learning | CVPR 2025 | https://arxiv.org/abs/2412.12032 | ViT-B/16; сначала самообучение на лицах VGGFace2 без меток, потом полное дообучение | Предобучение: VGGFace2 (3,3 млн лиц); дообучение: FF++ c23 (для DiFF только часть DeepFakes) | Celeb-DF v2, DFDC, DFDCP, WildDeepfake; DiFF (T2I, I2I, FS, FE); ещё защита от предъявления фото | FS, FR; в тесте DiFF ещё EFS и FE | И по кадрам, и по видео | https://github.com/wolo-wolo/FSFM-CVPR25 и https://huggingface.co/Wolowolo/fsfm-3c (код и веса) |
| 28 | AI-Face | AI-Face: A Million-Scale Demographically Annotated AI-Generated Face Dataset and Fairness Benchmark | CVPR 2025 | https://arxiv.org/abs/2406.00783 | Набор данных и бенчмарк справедливости: 12 детекторов (Xception, EfficientNet-B4, ViT-B/16, F3Net, SPSL, SRM, UCF, UnivFD на CLIP, CORE, три "справедливых") | AI-Face (свой): кадры из FF++, DFDC, DFD, Celeb-DF v2, плюс 10 GAN и 8 диффузионных моделей; настоящие из FFHQ и IMDB-WIKI | Тестовая часть AI-Face; обобщение справедливости: CCv2, DF-Platter, GenData | FS и FR (из видео), EFS (GAN, диффузия), FE (AttGAN, STGAN, inpainting) | По изображениям | https://github.com/Purdue-M2/AI-Face-FairnessBench (код и ссылка на данные) |
| 29 | VB-StA | Generalizing Deepfake Video Detection with Plug-and-Play: Video-Level Blending and Spatiotemporal Adapter Tuning | CVPR 2025 | https://arxiv.org/abs/2408.17065 | CLIP ViT-L/14 заморожен; обучается пространственно-временной адаптер; вход: клип из 8 кадров | FF++ c23 плюс видео-псевдофейки | Celeb-DF v2, DFD, DFDC, DFDCP, DeeperForensics-1.0, WildDeepfake, FFIW | FS, FR | По видео (это видео-метод, сравнивают и с покадровыми) | Обещан (в поиске всплывает github.com/YZY-stack/StA4Deepfake), но ссылка при проверке дала 404 |
| 30 | M2F2-Det | Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector | CVPR 2025 | https://arxiv.org/abs/2503.20188 | Детектор EfficientNet-B4 плюс CLIP ViT-L/14-336 плюс языковая модель Vicuna-7b для объяснений | FF++ (c23 и c40); для перекрёстной проверки: настоящие и псевдофейки из FF++ | Celeb-DF (версия не указана), WildDeepfake, DFD, DFDC, FFIW; DD-VQA для объяснений | FS, FR | Вход: один кадр; уровень метрики прямо не назван | https://github.com/CHELSEA234/M2F2_Det (код и веса) |
| 31 | SUR-LID | Stacking Brick by Brick: Aligned Feature Isolation for Incremental Face Forgery Detection | CVPR 2025 | https://arxiv.org/abs/2411.11396 | EfficientNet-B4, обучается целиком; дообучение по очереди на новых наборах | По очереди: SDv21 (DiffusionFace), FF++, DFDCP, Celeb-DF v2; либо FF++, MCNet, BlendFace, StyleGAN3 из DF40; либо FF++, DFDCP, DFD, Celeb-DF | Невиданные наборы (таблица 6, список целиком не извлёк; есть SDv15) | FS, FR, EFS | По кадрам (есть и по видео) | https://github.com/beautyremain/SUR-LID (предварительный код; веса не указаны) |
| 32 | DeepFake-Adapter | DeepFake-Adapter: Dual-Level Adapter for DeepFake Detection | IJCV 2025 (arXiv 2023) | https://arxiv.org/abs/2306.00863 | ViT-Base (ImageNet-21K) заморожен; обучаются два вида адаптеров (около 20% от числа параметров ViT) | FF++ c23 и c40 (часто только части DeepFakes и FaceSwap) | Celeb-DF (версия не указана), DFDC, DeeperForensics-1.0; ещё проба на диффузионных картинках | FS в первую очередь, FR | Не указано на странице | https://github.com/rshaojimmy/DeepFake-Adapter (код) |
| 33 | MFCLIP | MFCLIP: Multi-modal Fine-grained CLIP for Generalizable Diffusion Face Forgery Detection | IEEE TIFS 2025 (том 20) | https://arxiv.org/abs/2409.09724 | CLIP ViT-B/32 (реализация OpenAI) плюс ветви шума и текста; что именно заморожено, не извлёк | GenFace; для перекрёстной проверки FF++ (сжатие не указано) | GenFace между генераторами и типами; FF++, DFDC, Celeb-DF (версия не указана), DeeperForensics-1.0 | EFS, FE (правка атрибутов), FS; упор на диффузию | По изображениям и кадрам, прямо не названо | https://github.com/Jenine-321/MFCLIP (в заголовке написано: код появится после публикации) |
| 34 | FreqDebias | FreqDebias: Towards Generalizable Deepfake Detection via Consistency-Driven Frequency Debiasing | CVPR 2025 | https://arxiv.org/abs/2509.22412 | ResNet-34 (ImageNet), обучается целиком | FF++ HQ (c23) | Celeb-DF v1, Celeb-DF v2, DFD, DFDCP, DFDC | FS, FR | По кадрам (по видео в приложении) | Не указано на странице |
| 35 | VLFFD | Towards General Visual-Linguistic Face Forgery Detection (V2) | CVPR 2025 | https://arxiv.org/abs/2502.20698 | CLIP с ViT-L, дообучается вместе с текстовой ветвью; отдельно дообучают LLaVA | FF++ HQ (c23) плюс свои текстовые описания подделок (FFTG) | DFD, DFDCP, WildDeepfake, Celeb-DF (версия не указана) | FS, FR | По кадрам | https://github.com/skJack/VLFFD (код и разметка; веса не проверены) |
| 36 | KFD (LVLM-DFD) | Unlocking the Capabilities of Large Vision-Language Models for Generalizable and Explainable Deepfake Detection | ICML 2025 | https://arxiv.org/abs/2503.14853 | Кодировщик ImageBind-Huge плюс языковая модель Vicuna-7B (схема PandaGPT) | В статье сказано: только настоящие данные FF++ (то есть с псевдофейками) | Celeb-DF v1, Celeb-DF v2, DFD, DFDCP, DFDC, DF40 | FS, FR; на DF40 ещё EFS | По видео | https://github.com/botianzhe/LVLM-DFD (код и чекпойнт) |

Про слова "обучается целиком": так помечены работы, где сеть берут с готовыми весами (обычно ImageNet) и в тексте нет слов о заморозке; отдельной фразы "обучаем все слои" в статье может не быть. Заморозка отмечена только там, где она прямо названа в статье.

Замечание по пункту 14 (CLIPping): это общий детектор сгенерированных картинок, лица там только часть тестов. Включён, потому что его просили и потому что он задаёт способ "заморозить CLIP и учить подсказки". Пункт 29 (VB-StA) это видео-метод, но он сравнивается с покадровыми и построен на той же CLIP ViT-L/14.

## Подсчёты по выборке (36 работ)

Одна работа может попасть в несколько строк (например, учат и на c23, и на c40), поэтому суммы больше числа работ.

### 1. На чём обучают

| Обучающий набор | Сколько работ | Номера в таблице |
|---|---|---|
| FF++ c23 | 23 из 36 | 1, 3, 5, 6, 7, 10, 11, 13, 15, 16, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 32, 34, 35 |
| FF++ c40/raw | 7 из 36 | 1, 3, 15, 17, 20, 30, 32 |
| свои синтетические склейки | 6 из 36 | 2, 4, 8, 10, 12, 29 |
| FF++ без подделок (псевдофейки) | 5 из 36 | 2, 4, 8, 12, 36 |
| FF++ (сжатие не указано) | 5 из 36 | 9, 18, 19, 31, 33 |
| свой набор данных | 5 из 36 | 11, 17, 18, 19, 28 |
| другое | 4 из 36 | 18, 27, 31, 33 |
| DF40 | 2 из 36 | 11, 31 |
| ProGAN | 2 из 36 | 14, 26 |
| Celeb-DF | 1 из 36 | 31 |
| DFDC/DFDCP | 1 из 36 | 31 |

Итого FF++ в любом виде участвует в обучении в 34 работах из 36. Не на FF++ учат только: №14 CLIPping (ProGAN) и №28 AI-Face (свой набор, но кадры FF++ входят в него как часть).

Пояснения к строкам:
- "FF++ c23": явно сказано c23 или HQ.
- "FF++ c40/raw": вдобавок к c23 или вместо него.
- "FF++ без подделок (псевдофейки)": из FF++ берут только настоящие кадры, подделки делают сами склейкой (Face X-ray, SBI, LAA-Net, FreqBlender, KFD).
- "свои синтетические склейки": метод сам создаёт поддельные примеры при обучении.
- "свой набор данных": статья вводит новый набор и на нём же учит (DF40, DiFF, GenFace, AI-Face, разметка DD-VQA).
- "другое": VGGFace2 для самообучения (FSFM), DiffusionForensics (DiFF), GenFace в чужой статье (MFCLIP), SDv21 из DiffusionFace (SUR-LID).
- GenImage как обучающий набор в выборке не встретился (Effort на нём только проверяют; на чём учат для этой проверки, я не извлёк).
- Celeb-DF и DFDC/DFDCP как обучающие встречаются только в SUR-LID (обучение по очереди) и как части AI-Face.

### 2. На чём проверяют (чужие наборы)

| Проверочный набор | Сколько работ | Номера в таблице |
|---|---|---|
| DFDC | 24 из 36 | 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 19, 20, 22, 23, 24, 25, 26, 27, 29, 30, 32, 33, 34, 36 |
| DFD | 19 из 36 | 2, 4, 5, 6, 7, 8, 9, 13, 15, 21, 23, 24, 25, 26, 29, 30, 34, 35, 36 |
| DFDCP | 19 из 36 | 2, 4, 6, 7, 10, 12, 13, 16, 20, 21, 22, 23, 25, 26, 27, 29, 34, 35, 36 |
| Celeb-DF v2 | 15 из 36 | 4, 6, 7, 8, 10, 16, 21, 22, 24, 25, 26, 27, 29, 34, 36 |
| WildDeepfake | 14 из 36 | 8, 13, 15, 16, 17, 20, 21, 22, 25, 26, 27, 29, 30, 35 |
| Celeb-DF (версия не указана) | 13 из 36 | 5, 9, 12, 13, 15, 17, 19, 20, 23, 30, 32, 33, 35 |
| Celeb-DF v1 | 8 из 36 | 2, 6, 7, 10, 24, 25, 34, 36 |
| DeeperForensics-1.0 | 8 из 36 | 6, 15, 19, 21, 26, 29, 32, 33 |
| FFIW | 5 из 36 | 4, 12, 26, 29, 30 |
| DF40 | 5 из 36 | 11, 21, 24, 26, 36 |
| наборы общих генераторов (GAN, диффузия) | 2 из 36 | 14, 26 |
| DiFF | 2 из 36 | 18, 27 |
| UADFV | 1 из 36 | 6 |
| FaceShifter | 1 из 36 | 6 |
| DiffSwap | 1 из 36 | 13 |
| DiffusionFace | 1 из 36 | 24 |
| другое (CCv2, DF-Platter, GenData) | 1 из 36 | 28 |
| GenFace | 1 из 36 | 33 |

Сводно: Celeb-DF любой версии: 29 из 36; DFDC или DFDCP (хотя бы один): 28 из 36.
Без чужих проверочных наборов: №1 FF++, №3 F3-Net (только FF++), №31 SUR-LID (список не извлёк). У наборов-бенчмарков (№11 DF40, №18 DiFF, №28 AI-Face) основная проверка идёт на своём наборе.
"Celeb-DF (версия не указана)": в статье написано просто Celeb-DF или CDF; по числу видео обычно это v2, но я этого не проверял.

### 3. Сети-основы по годам

Считается основная сеть предложенного метода. Если в методе две сети, работа стоит в двух строках. Наборы-бенчмарки (№6 DeepfakeBench, №11 DF40, №18 DiFF, №28 AI-Face) вынесены в строку "бенчмарк, несколько сетей".

| Сеть-основа | Якоря 2019-2023 | 2024 | 2025 | Номера |
|---|---|---|---|---|
| EfficientNet-B4 | 1 | 7 | 2 | 4, 7, 8, 10, 12, 13, 15, 20, 30, 31 |
| CLIP ViT-L | 0 | 1 | 6 | 14, 22, 25, 26, 29, 30, 35 |
| Xception | 3 | 1 | 1 | 1, 3, 5, 9, 24 |
| бенчмарк, несколько сетей | 1 | 2 | 1 | 6, 11, 18, 28 |
| ViT-B (ImageNet) | 0 | 1 | 2 | 13, 21, 32 |
| HRNet | 1 | 0 | 0 | 2 |
| SwinV2-B | 0 | 1 | 0 | 16 |
| BLIP ViT-B/16 | 0 | 1 | 0 | 17 |
| своя архитектура | 0 | 1 | 0 | 19 |
| ViT-S | 0 | 1 | 0 | 20 |
| CLIP ViT-B/16 | 0 | 0 | 1 | 23 |
| ViT-B/16 (самообучение на лицах) | 0 | 0 | 1 | 27 |
| CLIP ViT-B/32 | 0 | 0 | 1 | 33 |
| ResNet-34 | 0 | 0 | 1 | 34 |
| ImageBind-Huge + LLM | 0 | 0 | 1 | 36 |

Работ 2024 года: 14, работ 2025 года: 16, якорей: 6.

Уточнения:
- "CLIP ViT-L": размер патча 14 прямо назван в №25, 26, 29 (ViT-L/14) и №30 (ViT-L/14-336); в №14, 22, 35 написано только ViT-Large или ViT-L.
- CLIP ViT-B: №23 UDD (ViT-B/16), №33 MFCLIP (ViT-B/32).
- "ViT-B (ImageNet)": обычный ViT-Base с весами ImageNet-21K (№21, 32) или без уточнения (№13, второй вариант).
- DINOv2 как основная сеть в выборке не встретилась ни разу. В Effort (№26) сказано, что другие большие сети сравнивают в отдельной таблице, но какие именно, я не извлёк.
- Swin: одна работа (№16 CDFA, SwinV2-B).
- Языковые модели сверху детектора: №30 (Vicuna-7b), №36 (Vicuna-7B), №35 (LLaVA), №17 (BLIP).
- Внутри бенчмарков: DeepfakeBench (Xception, ResNet-34, EfficientNet-B4), DF40 (Xception и методы на нём, CLIP-base, CLIP-large), DiFF (Xception, F3-Net, EfficientNet, DIRE), AI-Face (Xception, EfficientNet-B4, ViT-B/16, UnivFD на CLIP и др.).

### 4. OpenForensics

В полном тексте всех 36 работ (вместе со списками литературы) слово OpenForensics не встречается ни разу: ни как обучающий набор, ни как проверочный, ни в таблицах сравнения наборов. Проверено поиском по сохранённым текстам страниц.
Что это за набор (по README https://github.com/ltnghia/openforensics): 115 тыс. картинок "в дикой среде", 334 тыс. лиц, сделан для поиска и сегментации нескольких поддельных лиц на одном фото; лежит открыто на Zenodo. То есть в литературе этого домена (один кадр с вырезанным лицом, обучение на FF++) он не в ходу. Один веб-поиск тоже не нашёл работ 2024-2025, где он был бы перекрёстным тестом; это не исчерпывающая проверка.

### 5. Доступ к наборам

Проверено по README или странице набора, если не сказано иное.

| Набор | Доступ | Чем подтверждено |
|---|---|---|
| FaceForensics++ (и части DFD, FaceShifter) | По заявке: Google-форма, ссылку на скрипт присылают после одобрения | README github.com/ondyari/FaceForensics |
| Celeb-DF v1 и v2 | По заявке: Google-форма или форма Tencent | README github.com/yuezunli/celeb-deepfakeforensics |
| DeeperForensics-1.0 | По заявке: условия использования и Google-форма | dataset/README в github.com/EndlessSora/DeeperForensics-1.0 |
| FFIW-10K | По заявке: форма "Terms to Use", просят учебную почту | README github.com/tfzhou/FFIW |
| WildDeepfake | README просит заполнить форму-соглашение; при этом набор лежит на Hugging Face и там не закрыт (gated: false) | README github.com/deepfakeinthewild/deepfake-in-the-wild и ответ API Hugging Face |
| DFDC и DFDCP | Страница Meta с кнопкой "Download the Dataset"; условия скачивания я не проверил | ai.meta.com/datasets/dfdc (открылась, деталей не видно) |
| DF40 | Открыто: прямые ссылки Google Drive и Baidu на обработанные кадры (тест около 93 ГБ, обучение около 50 ГБ) и на настоящие кадры FF++ и Celeb-DF; для "сырых" данных вверху есть Google-форма. Лицензия CC BY-NC 4.0 | README github.com/YZY-stack/DF40 |
| DiFF | Поддельные картинки: открыто на Google Drive. Настоящие картинки и подсказки: по заявке (Google-форма) | README github.com/iLearn-Lab/MM24-DiFF |
| AI-Face | Открыто: прямая ссылка SharePoint в README, лицензия CC BY-NC-ND 4.0 | README github.com/Purdue-M2/AI-Face-FairnessBench |
| GenFace | Открыто: прямая ссылка Baidu в README, только для некоммерческих исследований | README github.com/Jenine-321/GenFace |
| DiffusionFace | Открыто: Zenodo, две части | README github.com/Rapisurazurite/DiffFace |
| OpenForensics | Открыто: Zenodo | README github.com/ltnghia/openforensics |
| Готовые обработанные копии наборов из DeepfakeBench (FF++, Celeb-DF, DFDC и др. в виде вырезанных лиц) | Открыто: прямые ссылки Google Drive и Baidu в README, без формы | README github.com/SCLBD/DeepfakeBench |
| ForgeryNet | Не проверено (README ведёт на страницу проекта, её не открывал) | README github.com/yinanhe/forgerynet |
| UADFV, DiffSwap, DF-Platter, CCv2, GenData, DiffusionForensics, VGGFace2, ProGAN (CNNDetection), GenImage, UniversalFakeDetect | Не проверено в этой сессии | страницы не открывал |

## Главные наблюдения

1. Обучающий стандарт один: FF++ со сжатием c23. Явно c23 или HQ названо в 23 работах из 36, а FF++ в любом виде участвует в обучении в 34 из 36. Не меньше 9 работ выборки (LSDA, ProDet, DF40, ED4, Forensics Adapter, Effort, VB-StA, SUR-LID, FreqDebias) прямо пишут, что берут обработку данных и настройки из DeepfakeBench.
2. Проверочный стандарт: Celeb-DF (в любой версии 29 из 36), DFDC или DFDCP (28 из 36), DFD (19), WildDeepfake (14). DeeperForensics (8) и FFIW (5) идут как добавка. DF40 как тест появляется только с конца 2024 (5 работ, считая саму DF40).
3. Смена сети-основы видна по годам. В 2024 чаще всего EfficientNet-B4 (7 работ из 14), CLIP одна работа. В 2025 чаще всего CLIP ViT-L (6 работ из 16), причём CLIP обычно заморожен, а учат малую добавку: адаптер, LoRA, подсказки, остаток SVD. EfficientNet-B4 и Xception остаются как простые бейзлайны.
4. Сильная ветка: учить без настоящих подделок, только на склейках из настоящих лиц (Face X-ray, SBI, LAA-Net, FreqBlender, ProDet частично, VB-StA, KFD). Она заточена под подмену лица, то есть под главный тип в проекте. FreqBlender прямо пишет, что полный синтез и правку не проверял.
5. Полный синтез и правку лица проверяют в основном на новых наборах: DF40 (FS, FR, EFS, FE), DiFF (диффузия), GenFace, AI-Face, DiffusionFace. Классическая связка "FF++ в Celeb-DF/DFDC" покрывает только FS и FR.
6. Уровень оценки смешан: часть работ считает AUC по кадрам (LSDA, ProDet, ED4, FreqDebias, DiffusionFake), часть по видео, усредняя кадры (SBI, LAA-Net, Effort, KFD), многие дают оба числа. Числа из разных таблиц нельзя сравнивать, не проверив уровень. Считается, что по видео AUC обычно выше; по таблицам я это отдельно не проверял.
7. OpenForensics в этой литературе не используется совсем (0 из 36, даже в ссылках). Он про несколько лиц на снимке и сегментацию, а не про бинарную оценку вырезанного лица.
8. Доступ: FF++, Celeb-DF, DeeperForensics, FFIW выдают по форме. Открыто лежат DF40 (обработанные кадры), поддельная часть DiFF, AI-Face, GenFace (Baidu), DiffusionFace, OpenForensics, а также готовые обработанные копии классических наборов в DeepfakeBench.

## Что не удалось проверить

- ICLR 2025: работ именно про подделку лиц не нашёл (поиск по arXiv дал только FakeShield про общие подделки картинок и работу про аудио). Официальный список ICLR не просматривал, так что это не доказательство отсутствия.
- TPAMI 2024-2025: отдельной работы в таблице нет. Forensics Adapter имеет расширенную версию с пометкой "TPAMI 2026" в комментарии arXiv. Поиск по DBLP не удался (сайт закрылся проверкой на бота).
- ECCV 2024 "Real Appearance Modeling for More General Deepfake Detection": есть в списке ECVA, но текста на arXiv я не нашёл, поэтому в таблицу не включал.
- TALL++ (IJCV), DomainForensics (TIFS 2024), "A Hitchhikers Guide to Fine-Grained Face Forgery Detection" (NeurIPS 2024 D&B), "Where the Devil Hides" (CVPR 2025), D3 (CVPR 2025): найдены, но не разобраны (видео, адаптация домена, VQA, атаки или не лица).
- VB-StA: ссылка на код github.com/YZY-stack/StA4Deepfake при проверке вернула 404. Есть ли код внутри DeepfakeBench, не подтвердил (страница дала ошибку 503).
- Код для RepDFD, UDD, CDFA, FreqBlender, FreqDebias, FoCus: на страницах arXiv ссылок нет; отдельный поиск делал только для UDD (не найдено).
- Наличие готовых весов не проверял для: LSDA (внутри DeepfakeBench), PG-FDD, DiffusionFake, ED4, SUR-LID, VLFFD, DD-VQA.
- Степень сжатия FF++ не названа на открытой странице у Face X-ray, SBI (в README: raw и c23), LAA-Net, PG-FDD, DiFF, GenFace, MFCLIP, SUR-LID.
- Версия Celeb-DF не названа в 13 работах (в таблице помечено). Уровень оценки (кадры или видео) прямо не назван у UCF, PG-FDD, FreqBlender, DeepFake-Adapter, M2F2-Det, MFCLIP, DD-VQA.
- SUR-LID: полный список невиданных проверочных наборов (таблица 6) не извлёк. ProDet и DF40: дополнительные наборы из приложений не разбирал. Effort: обучающий набор для проверки на GenImage и список "других больших сетей" не извлёк.
- MoE-FFD вышла в IEEE TDSC, ED4 в IEEE TIP: это не TPAMI/IJCV/TIFS, но обе работы были в списке обязательных.
- DFDC и DFDCP: условия скачивания не подтверждены. ForgeryNet и ряд малых наборов: доступ не проверен.
- Название Forensics Adapter на CVPR 2025: "Adapting CLIP for Generalizable Face Forgery Detection"; на arXiv (v4) слово "Unleashing". Это одна и та же работа, версия arXiv расширена.
- Годы журнальных работ взяты из BibTeX в README авторов (CFM, GenFace: 2024; MFCLIP, MoE-FFD: 2025) и из комментариев arXiv (DeepFake-Adapter: IJCV 2025; FoCus: TIFS 2024). На сайте IEEE не сверял.
