# Сборщик единого ноутбука проекта deepfake_detection.ipynb из текстовых ячеек (_cells_*.py).
# Ноутбук один на весь проект: новые части (чекпойнты 3-7) добавляются файлами _cells_part2_*.py и т. д.
# Запуск: .venv/bin/python notebooks/_build_eda.py
#         .venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/deepfake_detection.ipynb --inplace --ExecutePreprocessor.kernel_name=hse_deepfake_eda --ExecutePreprocessor.timeout=3600
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cells_intro_1_3 import CELLS as STEPS_1_3  # noqa: E402
from _cells_4 import CELLS as STEP_4  # noqa: E402
from _cells_5_7 import CELLS as STEPS_5_7  # noqa: E402
from _cells_8_model import CELLS as STEP_8  # noqa: E402
from _cells_summary import CELLS as SUMMARY  # noqa: E402
from _cells_appendix import CELLS as APPENDIX  # noqa: E402


def build(out_name="deepfake_detection.ipynb"):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "hse_deepfake_eda", "display_name": "HSE Deepfake EDA", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, text in STEPS_1_3 + STEP_4 + STEPS_5_7 + STEP_8 + SUMMARY + APPENDIX:
        text = text.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nbf.write(nb, HERE / out_name)
    print("cells:", len(nb.cells))


if __name__ == "__main__":
    build()
