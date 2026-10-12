# Шаг 2 плана EDA: поиск дублей и почти-дублей кадров и лиц.
# Схема: dHash (быстрый отбор кандидатов) -> проверка пикселями (MAE) -> группы.
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def close_pairs(hashes, max_dist=4, chunk=2000):
    """Все пары (i, j), i < j, у которых расстояние Хэмминга между хэшами <= max_dist.
    Прямой перебор всех пар блоками по chunk строк: просто и без приближений.
    Для 70 тысяч кадров это около 2,5 млрд сравнений, numpy делает их за секунды."""
    h = np.asarray(hashes, dtype=np.uint64)
    out_i, out_j, out_d = [], [], []
    for start in range(0, len(h), chunk):
        block = h[start:start + chunk]
        # Сравниваем блок только с элементами правее (j > i), чтобы не считать пары дважды
        rest = h[start:]
        d = np.bitwise_count(block[:, None] ^ rest[None, :])
        ii, jj = np.nonzero(d <= max_dist)
        keep = jj > ii  # j > i внутри общей нумерации
        out_i.append(ii[keep] + start)
        out_j.append(jj[keep] + start)
        out_d.append(d[ii[keep], jj[keep]])
    return pd.DataFrame({"i": np.concatenate(out_i), "j": np.concatenate(out_j),
                         "hamming": np.concatenate(out_d).astype(int)})


def background_mask(boxes, width, height, size=64):
    """Маска фона на миниатюре size x size: 1 там, где нет ни одной рамки лица.
    boxes: список (x, y, w, h) в пикселях исходного кадра."""
    m = np.ones((size, size), bool)
    sx, sy = size / width, size / height
    for x, y, w, h in boxes:
        x0, y0 = int(np.floor(x * sx)), int(np.floor(y * sy))
        x1, y1 = int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))
        m[max(y0, 0):y1, max(x0, 0):x1] = False
    return m


def pixel_check(pairs, thumbs, boxes_by_row, sizes):
    """Для каждой пары кадров считает:
    mae_full: средняя абсолютная разница яркости миниатюр 64x64 (0..255);
    mae_bg:   то же, но только по фону (вне рамок лиц ОБОИХ кадров).
    Если два кадра сделаны из одного исходного фото, но лица подменены по-разному,
    mae_full может быть заметной, а mae_bg почти нулевой."""
    mae_full, mae_bg, bg_share = [], [], []
    for i, j in zip(pairs["i"], pairs["j"]):
        a, b = thumbs[i].astype(np.int16), thumbs[j].astype(np.int16)
        diff = np.abs(a - b)
        m = background_mask(boxes_by_row[i], *sizes[i]) & background_mask(boxes_by_row[j], *sizes[j])
        mae_full.append(diff.mean())
        mae_bg.append(diff[m].mean() if m.sum() > 50 else np.nan)
        bg_share.append(m.mean())
    out = pairs.copy()
    out["mae_full"], out["mae_bg"], out["bg_share"] = mae_full, mae_bg, bg_share
    return out


def groups_from_pairs(n, pairs):
    """Связные компоненты графа «кадр - кадр, если они дубли».
    Если A~B и B~C, то A, B, C попадают в одну группу (одно исходное фото)."""
    if len(pairs) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs["i"], pairs["j"])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels


def iou(a, b):
    """IoU (Intersection over Union) двух рамок (x, y, w, h): площадь пересечения / площадь объединения.
    0 = не пересекаются, 1 = совпадают."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0
