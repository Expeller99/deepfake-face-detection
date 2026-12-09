# Сборщик ноутбуков проекта из текстовых ячеек (_cells_*.py):
#   deepfake_detection.ipynb  единый ноутбук проекта (части 1 и 2, дальше части следующих чекпойнтов)
#   ML.ipynb                  файл для чекпойнта 3: короткая шапка + часть 2, проходит отдельно
# Запуск: .venv/bin/python notebooks/_build_eda.py [папка]   (без папки пишет в notebooks/, поверх выполненных!)
#         .venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/deepfake_detection.ipynb --inplace --ExecutePreprocessor.kernel_name=hse_deepfake_eda --ExecutePreprocessor.timeout=3600
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cells_intro_1_3 import CELLS as STEPS_1_3  # noqa: E402
from _cells_4 import CELLS as STEP_4  # noqa: E402
from _cells_5_7 import CELLS as STEPS_5_7  # noqa: E402
from _cells_8_face_prep import CELLS as STEP_8  # noqa: E402
from _cells_summary import CELLS as SUMMARY  # noqa: E402
from _cells_appendix import CELLS as APPENDIX  # noqa: E402
from _cells_part2_9 import CELLS as PART2_9  # noqa: E402
from _cells_part2_10_11 import CELLS as PART2_10_11  # noqa: E402
from _cells_part2_12_13 import CELLS as PART2_12_13  # noqa: E402
from _cells_part2_14_15 import CELLS as PART2_14_15  # noqa: E402
from _cells_part2_16_17 import CELLS as PART2_16_17  # noqa: E402

PART1 = STEPS_1_3 + STEP_4 + STEPS_5_7 + STEP_8 + SUMMARY + APPENDIX
PART2 = PART2_9 + PART2_10_11 + PART2_12_13 + PART2_14_15 + PART2_16_17
ML_HEAD = [("md", r"""
# Чекпойнт 3. Первые модели для детекции дипфейков

**Годовой проект, НИУ ВШЭ, магистратура «Искусственный интеллект», 2026–2027.** Автор: Андрей Устамчук.

**Задача проекта:** по фото лица определить, настоящее оно (real) или поддельное (fake).

**Данные:** OpenForensics (Le et al., ICCV 2021): любительские фото, на которых часть лиц заменена лицами,
нарисованными нейросетью. Метка стоит на каждом лице.

Этот файл повторяет часть 2 единого ноутбука проекта `deepfake_detection.ipynb`. Ссылки на разделы 1–8 и
шаги 1–7 ведут в его часть 1 (разведочный анализ, чекпойнт 2): ноутбук [deepfake_detection.ipynb](deepfake_detection.ipynb),
он же в PDF [pdf/deepfake_detection.pdf](../pdf/deepfake_detection.pdf). Что оттуда важно знать здесь:

- больше половины исходных фото лежит в датасете в нескольких копиях, поэтому данные делим по исходному фото;
- рамка разметки у подделок теснее и сама подсказывает метку, поэтому лица находим детектором YuNet,
  выравниваем по пяти точкам (глаза, нос, углы рта) и вырезаем с запасом 1,3;
- лица меньше 32 px, с противоречивой разметкой и с подменённым соседом в кропе не берём;
- все подделки сделаны одним способом 2021 года: два генератора лиц (GAN) и одна схема вклейки с двумя видами маски.
""")]


def build(cells, path):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "hse_deepfake_eda", "display_name": "HSE Deepfake EDA", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, text in cells:
        if kind == "todo":              # вывод ещё не написан: ждём чисел
            continue
        text = text.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nbf.write(nb, path)
    print(path.name, "ячеек:", len(nb.cells))


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    build(PART1 + PART2, out / "deepfake_detection.ipynb")
    build(ML_HEAD + PART2, out / "ML.ipynb")
    left = [t.strip().split("\n")[0] for k, t in PART1 + PART2 if k == "todo"]      # дальше первой строки может лежать черновик
    print("Не написано выводов:", len(left), *left, sep="\n  ")
