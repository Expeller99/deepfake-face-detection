# Выполняет ноутбук, собранный в стороне, и только потом кладёт готовый файл в notebooks/.
# Так в notebooks/ никогда не лежит пустая версия.
# Запуск: .venv/bin/python notebooks/_run.py ПАПКА_СБОРКИ deepfake_detection ML
import shutil
import sys
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
build = Path(sys.argv[1])
for name in sys.argv[2:]:
    t = time.time()
    nb = nbf.read(build / f"{name}.ipynb", 4)
    client = NotebookClient(nb, timeout=3600, kernel_name="hse_deepfake_eda", resources={"metadata": {"path": str(HERE)}})
    try:
        client.execute()
    finally:                              # при ошибке выполненная часть остаётся в папке сборки
        nbf.write(nb, build / f"{name}_executed.ipynb")
    shutil.copy(build / f"{name}_executed.ipynb", HERE / f"{name}.ipynb")
    print(f"{name}: готово за {(time.time() - t) / 60:.1f} мин")
