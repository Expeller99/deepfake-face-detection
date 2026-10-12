# Сборщик ноутбука EDA_part1.ipynb из текстовых ячеек.
# Ячейки хранятся в _cells_*.py, чтобы текст было удобно править и пересобирать ноутбук.
# Запуск: .venv/bin/python notebooks/_build_part1.py
#         .venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/EDA_part1.ipynb --inplace
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cells_intro_1_3 import CELLS as PART_A  # noqa: E402
from _cells_4_7 import CELLS as PART_B  # noqa: E402
from _cells_appendix import CELLS as APPENDIX  # noqa: E402


def build(out_name="EDA_part1.ipynb"):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "hse_deepfake_eda", "display_name": "HSE Deepfake EDA", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, text in PART_A + PART_B + APPENDIX:
        text = text.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nbf.write(nb, HERE / out_name)
    print("cells:", len(nb.cells))


if __name__ == "__main__":
    build()
