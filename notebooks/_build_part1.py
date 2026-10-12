# Сборщик ноутбука EDA_part1.ipynb из текстовых ячеек.
# Ячейки хранятся здесь, чтобы текст было удобно править и пересобирать ноутбук.
# Запуск: .venv/bin/python notebooks/_build_part1.py && .venv/bin/python -m jupyter nbconvert --to notebook --execute ...
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cells_part1_s0_3 import CELLS as CELLS_0_3  # noqa: E402

try:
    from _cells_part1_s4_7 import CELLS as CELLS_4_7  # noqa: E402
except ImportError:
    CELLS_4_7 = []


def build(out_name="EDA_part1.ipynb", include_4_7=True):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "hse_deepfake_eda", "display_name": "HSE Deepfake EDA", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    cells = CELLS_0_3 + (CELLS_4_7 if include_4_7 else [])
    for kind, text in cells:
        text = text.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text))
    nbf.write(nb, HERE / out_name)
    print("cells:", len(nb.cells))


if __name__ == "__main__":
    # --upto3: собрать только введение и шаги 1-3 (контрольная точка)
    build(include_4_7="--upto3" not in sys.argv)
