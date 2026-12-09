# Признаки «по формулам»: 339 чисел на лицо, 7 групп.
# Вход: центр кропа 208 px (запас x1,3), RGB uint8. Сеть здесь не участвует.
import numpy as np
import cv2

from of_baseline import fft_profile

VIEW = 208
_yy, _xx = np.indices((VIEW, VIEW)) - VIEW / 2
_rad = np.hypot(_yy, _xx) / (VIEW / 2)                       # расстояние от центра, 1 = край кропа
_ang = np.degrees(np.arctan2(_yy, _xx)) % 180
_window = np.outer(np.hanning(VIEW), np.hanning(VIEW))


def radial_spectrum(gray, rgb):
    """64: сколько энергии на каждой частоте, от крупных пятен до мелкой ряби (baseline из EDA)."""
    return fft_profile(rgb)


_dir_bin = (((_ang + 22.5) // 45).astype(int) % 4) * 16 + np.minimum((_rad * 16).astype(int), 15)
_dir_ok = _rad < 1


def direction_spectrum(gray, rgb):
    """64: то же, но отдельно по 4 направлениям (16 частот в каждом)."""
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray * _window))) ** 2)
    s = np.bincount(_dir_bin[_dir_ok], p[_dir_ok], 64) / np.bincount(_dir_bin[_dir_ok], minlength=64)
    return s - s.mean()


_D = np.array([[np.sqrt((1 if u == 0 else 2) / 8) * np.cos((2 * x + 1) * u * np.pi / 16) for x in range(8)]
               for u in range(8)])


def dct_blocks(gray, rgb):
    """63: средний размер каждой частоты DCT в блоках 8x8 (той же сеткой пользуется JPEG)."""
    b = gray.reshape(VIEW // 8, 8, VIEW // 8, 8).transpose(0, 2, 1, 3)
    c = _D @ b @ _D.T
    return np.log1p(np.abs(c)).mean((0, 1)).ravel()[1:]


def lbp(gray, rgb):
    """28: локальные бинарные узоры (uniform LBP). Для каждого пикселя смотрим, какие соседи по кругу
    светлее его. 8 соседей на радиусе 1 (10 чисел) и 16 на радиусе 2 (18 чисел)."""
    out = []
    g = gray.astype(np.float32)
    for n, r in [(8, 1), (16, 2)]:
        bits = []
        for a in 2 * np.pi * np.arange(n) / n:
            M = np.float32([[1, 0, r * np.cos(a)], [0, 1, -r * np.sin(a)]])
            nb = cv2.warpAffine(g, M, (VIEW, VIEW), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REFLECT)
            bits.append(nb >= g - 1e-3)
        bits = np.stack(bits)
        jumps = (bits != np.roll(bits, 1, 0)).sum(0)
        code = np.where(jumps <= 2, bits.sum(0), n + 1)      # «ровные» узоры по числу единиц, остальные вместе
        h = np.bincount(code.ravel(), minlength=n + 2) / code.size
        out.append(np.sqrt(h))
    return np.concatenate(out)


_KV = np.float32([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]) / 12
_D2 = np.float32([[1, -2, 1]])


def _residuals(ch):
    """Пять способов убрать содержание и оставить шум."""
    f = ch.astype(np.float32)
    return [f - cv2.GaussianBlur(f, (0, 0), 1), f - cv2.medianBlur(ch, 3).astype(np.float32),
            cv2.filter2D(f, -1, _D2), cv2.filter2D(f, -1, _D2.T), cv2.filter2D(f, -1, _KV)]


def _noise_stats(r):
    m, s = r.mean(), r.std() + 1e-3
    z = (r - m) / s
    return [np.log(s), np.log(np.abs(r).mean() + 1e-3), np.clip((z ** 3).mean(), -5, 5), np.log((z ** 4).mean() + 1e-3),
            (z[:, 1:] * z[:, :-1]).mean(), (z[1:] * z[:-1]).mean()]


def noise_residual(gray, rgb):
    """90: 3 канала (яркость и 2 цветовых) x 5 фильтров x 6 чисел (размах, форма, связь соседей)."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    return np.array([v for k in range(3) for r in _residuals(np.ascontiguousarray(ycc[..., k])) for v in _noise_stats(r)])


def color(gray, rgb):
    """18: среднее, разброс и асимметрия каналов, их связь между собой, оттенок и насыщенность."""
    f = rgb.reshape(-1, 3).astype(np.float32)
    m, s = f.mean(0), f.std(0) + 1e-3
    z = (f - m) / s
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).reshape(-1, 3).astype(np.float32)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    corr = [(z[:, a] * z[:, b]).mean() for a, b in [(0, 1), (1, 2), (0, 2)]]
    return np.r_[m, s, (z ** 3).mean(0), corr, ycc[:, 1:].mean(0), ycc[:, 1:].std(0), sat.mean(), sat.std()]


_in = (_xx / 0.50) ** 2 + (_yy / 0.65) ** 2 < (VIEW / 2) ** 2      # овал лица
_out = (_xx / 0.75) ** 2 + (_yy / 0.90) ** 2 > (VIEW / 2) ** 2     # кайма вокруг


def center_vs_edge(gray, rgb):
    """12: насколько лицо отличается от каймы вокруг по резкости, шуму и цвету. При подмене лицо
    вклеено, а окружение настоящее. Серые поля за краем кадра (ровно 127) не считаем."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    real = ~(rgb == 127).all(-1)
    a, b = _in & real, _out & real
    if b.sum() < 200 or a.sum() < 200:
        return np.zeros(12)
    f = ycc.astype(np.float32)
    lap = cv2.Laplacian(f[..., 0], cv2.CV_32F)
    grad = np.hypot(cv2.Sobel(f[..., 0], -1, 1, 0), cv2.Sobel(f[..., 0], -1, 0, 1))
    kv = cv2.filter2D(f[..., 0], -1, _KV)
    ratio = lambda v: np.log((np.abs(v[a]).mean() + 0.1) / (np.abs(v[b]).mean() + 0.1))
    noise = [f[..., k] - cv2.GaussianBlur(f[..., k], (0, 0), 1) for k in range(3)]
    return np.r_[ratio(lap), ratio(grad), ratio(kv), [ratio(n) for n in noise],
                 [f[..., k][a].mean() - f[..., k][b].mean() for k in range(3)],
                 [np.log((f[..., k][a].std() + 1) / (f[..., k][b].std() + 1)) for k in range(3)]]


GROUPS = {"radial": radial_spectrum, "direction": direction_spectrum, "dct": dct_blocks, "lbp": lbp,
          "noise": noise_residual, "color": color, "center_edge": center_vs_edge}
SIZES = {"radial": 64, "direction": 64, "dct": 63, "lbp": 28, "noise": 90, "color": 18, "center_edge": 12}


def columns(groups=None):
    """Номера столбцов нужных групп в общей матрице признаков."""
    start, out = 0, []
    for g, n in SIZES.items():
        if groups is None or g in groups:
            out += range(start, start + n)
        start += n
    return out


def all_features(view):
    """Все 7 групп подряд, 339 чисел."""
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.concatenate([fn(gray, view) for fn in GROUPS.values()]).astype(np.float32)
