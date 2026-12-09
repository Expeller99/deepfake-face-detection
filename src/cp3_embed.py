# Чекпойнт 3: описания лиц базовой модели (512 чисел перед выходом) для карты UMAP в ноутбуке.
# Запуск: .venv/bin/python src/cp3_embed.py   -> results/cache/cp3/emb_align_flip_100_42.npy
# Строка i массива соответствует строке i файла emb_align_flip_100_42_rows.npy (номер в index.parquet).
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp3_net import CP3, Crops, batches, load_index, to_input  # noqa: E402
from of_baseline import device, resnet  # noqa: E402


def main(name="align_flip_100_42"):
    import torch
    model = resnet(pretrained=False)
    model.fc = torch.nn.Linear(512, 1)
    model.load_state_dict(torch.load(CP3 / f"net_{name}.pt"))
    w, b = model.fc.weight.detach().numpy(), model.fc.bias.detach().numpy()
    model.fc = torch.nn.Identity()                 # убираем выход: сеть отдаёт 512 чисел
    dev = device()
    model = model.to(dev).eval()
    idx = load_index()
    rows = idx.index[idx["part"].isin(["val", "test"])].to_numpy()
    with torch.no_grad():
        E = np.concatenate([model(to_input(x, dev)).cpu().numpy()
                            for _, x in batches(Crops("align"), np.array_split(rows, len(rows) // 256))])
    np.save(CP3 / f"emb_{name}.npy", E.astype(np.float32))
    np.save(CP3 / f"emb_{name}_rows.npy", rows)
    # проверка: описания, умноженные на веса выхода, должны дать те же баллы, что записаны при обучении
    import pandas as pd
    s = pd.read_parquet(CP3 / f"scores_{name}.parquet")
    s = s[(s["degrade"] == "clean") & s["part"].isin(["val", "test"])].set_index("row")["score"].loc[rows].to_numpy()
    print(E.shape, "наибольшее расхождение с баллами:", np.abs((E @ w.T)[:, 0] + b[0] - s).max())


if __name__ == "__main__":
    main()
