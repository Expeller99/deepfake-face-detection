# Единый вид графиков части 2 ноутбука (matplotlib).
#
# Зачем этот файл. Часть 1 рисовала каждый график отдельно, с мелкими подписями. В части 2 графики
# однотипные (сравнение моделей, кривая обучения, таблица аугментаций, матрица ошибок, галерея лиц),
# поэтому вид задан один раз здесь: крупные подписи по-русски, белый фон, десятичная запятая,
# те же цвета real и fake, что в части 1.
#
# Подключение (один раз, в первой ячейке части 2):
#
#     import plot_style as ps
#
# Общие правила для всех пяти функций:
#   * функция сама создаёт рисунок шириной 8 дюймов и возвращает его (fig); после вызова пишем
#     plt.show(), как в части 1, иначе Jupyter покажет рисунок дважды;
#   * стиль действует только внутри функции, графики части 1 не меняются;
#   * title: заголовок; note: строка «как читать» под графиком (None = строка по умолчанию,
#     "" = без строки);
#   * числа на графике пишутся с запятой; сколько знаков, задаёт digits.
#
# 1) Сравнение многих моделей: точки с разбросом.
#    Таблица «длинная»: строка = один запуск модели на одном наборе.
#
#     ps.compare_models(simple, value="tpr1", model="модель", hue="eval_set",
#                       title="Простые модели на признаках по формулам",
#                       xlabel="TPR при 1% ложных тревог", highlight="логистическая регрессия")
#
#    value: столбец с метрикой или список столбцов (тогда панель на каждую метрику, xlabel тоже список);
#    hue: столбец, по которому точки красятся (набор Val и Test-Dev, вид признаков); можно не задавать;
#    panel: столбец, по которому график делится на панели (вместо списка в value);
#    order: свой порядок моделей сверху вниз (по умолчанию от лучшей к худшей по первой панели);
#    highlight: имя модели, которую надо выделить (базовая модель);
#    values: писать ли справа «среднее ± отклонение» (по умолчанию да, если панель одна).
#    Если у модели несколько запусков: мелкие точки = запуски, крупная = среднее, отрезок = ± отклонение.
#
# 2) Кривая обучения: среднее и отклонение по запускам.
#
#     ps.learning_curve(curve, x="frac", value="tpr1", series="eval_set",
#                       title="Сколько подделок ловим при разном объёме обучения",
#                       xlabel="доля обучающих лиц", ylabel="TPR при 1% ложных тревог")
#
#    x: доля данных или число лиц; series: столбец с линиями (можно не задавать);
#    доли 0,1 ... 1 подписываются процентами сами; если доли записаны как 10 ... 100, добавить x_percent=True;
#    log_x=True: ось x логарифмическая, шаги 10, 25, 50, 100% стоят примерно на равном расстоянии;
#    для графика «качество по проходам обучения»: log_x=False, labels=False (без чисел у точек).
#
# 3) Таблица-теплокарта «аугментация x порча».
#    На входе готовая таблица: строки = чем учили, столбцы = на чём проверяли, в клетках среднее.
#
#     mean = runs.pivot_table(index="аугментация", columns="порча", values="tpr1", aggfunc="mean")
#     std = runs.pivot_table(index="аугментация", columns="порча", values="tpr1", aggfunc="std")
#     ps.heatmap(mean, std=std, title="Сколько подделок ловим, Val",
#                xlabel="на чём проверяли", ylabel="чем учили")
#     ps.heatmap(mean, delta_from="без аугментаций", title="Что дала каждая аугментация, Val")
#
#    Без delta_from: чем темнее клетка, тем больше число. С delta_from="имя строки": цвет показывает
#    разницу с этой строкой (синее = лучше, красное = хуже, серое = так же), под числом написана разница.
#    Если метрика «меньше = лучше» (ложные тревоги, пропуски, EER), добавить higher_is_better=False:
#    без delta_from шкала станет красной (тёмно-красное = много = плохо), с delta_from поменяются
#    местами синее и красное. Свою шкалу можно задать через cmap=.
#    Порядок строк и столбцов берётся из таблицы: расставить через .reindex() до вызова.
#
# 4) Матрица ошибок: число лиц и доля в каждой клетке.
#
#     ps.confusion(y_true, y_pred, title="Базовая модель на Val, порог 0,62")
#     ps.confusion(matrix=[[5940, 60], [410, 5590]])      # то же по готовым числам
#
#    y_true, y_pred: 1 = fake, 0 = real (или строки "fake" и "real"). Матрица: строки = что на самом
#    деле (real, fake), столбцы = ответ модели (real, fake). Доля считается по строке: во второй клетке
#    первой строки стоит доля ложных тревог, в первой клетке второй строки доля пропущенных подделок.
#    Две матрицы рядом: fig, axes = plt.subplots(1, 2, figsize=(11, 4.4)); ps.confusion(..., ax=axes[0]).
#
# 5) Сетка лиц с баллом и атрибутами (худшие примеры).
#
#     ps.face_grid(images, labels, scores, attrs=["41 px, профиль", "230 px, анфас", ...],
#                  title="Подделки, которые модель пропустила", ncols=4)
#
#    images: список картинок (массивы HxWx3, uint8); labels: "real" или "fake" (или 0 и 1) для каждой;
#    scores: балл модели от 0 до 1; attrs: строка под каждой картинкой, перенос строки через "\n".
#    Рамка картинки: цвет класса из части 1. Над картинкой метка и балл, под ней атрибуты.
#    Для телефона и PDF лучше 4 лица в ряд и не больше 2 рядов на рисунок.
#
# Свои графики в том же виде:
#
#     with ps.style():
#         fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.6))
#         ax.hist(scores[y == 0], color=ps.PLOT_COLOR["real"]); ps.comma_axis(ax.xaxis)
#
# Про PDF. src/make_pdf.py ужимает любую картинку до 90 мм по высоте. Рисунок шириной 8 дюймов и
# высотой до 3,8 дюйма встаёт на всю ширину страницы, шрифт графика тогда почти равен шрифту текста.
# Рисунок выше 3,8 дюйма уменьшается, подписи становятся мельче: длинные списки лучше делить на два рисунка.
import textwrap
from contextlib import contextmanager

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter, NullFormatter

# ------------------------------------------------------------------ цвета
# Те же значения, что в src/of_data.py (часть 1). Менять только вместе.
PLOT_COLOR = {"real": "#1baf7a", "fake": "#eb6834"}
SPLIT_COLOR = {"Train": "#2a78d6", "Val": "#4a3aa7", "Test-Dev": "#eda100"}

INK = "#1f1f1f"       # основной текст
GRAY = "#666666"      # второстепенный текст
GRID = "#e8e8e8"      # сетка и оси
BLUE = "#2a78d6"      # один ряд без деления на группы

# Ряды «от простого к сложному» (виды признаков, размер модели): один синий тон, светлый и тёмный.
STEP_COLOR = ["#84b9f3", "#2a78d6", "#0e3d7e"]
# Запасной набор для прочих рядов, не больше четырёх.
OTHER_COLOR = ["#2a78d6", "#eda100", "#4a3aa7", "#8a8a8a"]
MARKERS = ["o", "s", "D", "^"]

# Как называть и красить значения, которые встречаются в таблицах результатов.
PRETTY = {"val": "Val", "test": "Test-Dev", "train": "Train", "real": "real", "fake": "fake"}
KNOWN_COLOR = {**PLOT_COLOR, **SPLIT_COLOR}

# Теплокарта «чем темнее, тем больше»: один синий тон.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "dfake_blue", ["#e3effd", "#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"])
# То же для чисел, где больше = хуже (ложные тревоги, пропуски, EER): один красный тон.
SEQUENTIAL_BAD = LinearSegmentedColormap.from_list(
    "dfake_red", ["#fdecea", "#f8c9c5", "#f1a09a", "#e5736d", "#d9453f", "#b22d28", "#8a1f1b"])
# Теплокарта разницы: красное = хуже, серое = так же, синее = лучше.
DIVERGING = LinearSegmentedColormap.from_list("dfake_delta", ["#d9453f", "#efefef", "#2a78d6"])
EMPTY_CELL = "#f3f3f3"

WIDTH = 8.0  # ширина рисунка в дюймах: в PDF встаёт на всю страницу без уменьшения шрифта

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 160,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "figure.constrained_layout.use": True,
    "font.family": "DejaVu Sans", "font.size": 13,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "legend.frameon": False,
    "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "both", "axes.grid.which": "major", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.alpha": 1.0, "grid.linestyle": "-",
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
    "lines.linewidth": 2, "lines.markersize": 8,
}


# ------------------------------------------------------------------ общие помощники
def style():
    """Стиль на время блока: with ps.style(): ... (графики вне блока не меняются)."""
    return mpl.rc_context(STYLE)


def apply_style():
    """Включить стиль до конца ноутбука (изменит и графики, нарисованные ниже по тексту)."""
    mpl.rcParams.update(STYLE)


def num(x, digits=2):
    """Число с десятичной запятой: 0.931 -> '0,93'."""
    if x is None or not np.isfinite(x):
        return "нет"
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x, digits=1):
    """Доля в процентах: 0.0123 -> '1,2%'."""
    return f"{100 * x:.{digits}f}".replace(".", ",") + "%"


def count(n):
    """Целое с пробелом между тысячами: 12345 -> '12 345'."""
    return f"{int(n):,}".replace(",", " ")


def comma_axis(axis, digits=None):
    """Подписи делений с запятой: ps.comma_axis(ax.xaxis)."""
    def fmt(v, _):
        d = digits
        if d is None:   # столько знаков, сколько нужно самому «длинному» делению: 0,70 и 0,75, а не 0,7 и 0,75
            d = max([len(f"{t:.4f}".rstrip("0").split(".")[1]) for t in axis.get_majorticklocs()] + [0])
        return f"{v:.{d}f}".replace(".", ",").replace("-", "−")
    axis.set_major_formatter(FuncFormatter(fmt))


def pretty(name):
    """Имя для подписи: 'val' -> 'Val', 'test' -> 'Test-Dev', остальное без изменений."""
    return PRETTY.get(str(name), str(name))


def series_colors(names):
    """Цвет каждому ряду. Известные имена (Val, Test-Dev, real, fake) получают цвета части 1."""
    names = list(names)
    if len(names) == 1:
        return {names[0]: KNOWN_COLOR.get(pretty(names[0]), BLUE)}
    if all(pretty(n) in KNOWN_COLOR for n in names):
        return {n: KNOWN_COLOR[pretty(n)] for n in names}
    palette = STEP_COLOR if len(names) <= 3 else OTHER_COLOR
    if len(names) == 2:
        palette = [STEP_COLOR[0], STEP_COLOR[2]]
    if len(names) > len(palette):
        raise ValueError(f"рядов {len(names)}, цветов {len(palette)}: разделите график на панели")
    return {n: palette[i] for i, n in enumerate(names)}


def _mean_std(values):
    # среднее и отклонение по запускам; при одном запуске отклонения нет
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, 0.0, v
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), v


def _mean_pm(mean, std, digits):
    return f"{num(mean, digits)} ± {num(std, digits)}" if std > 0 else num(mean, digits)


def _signed(x, digits):
    # разница со знаком: +0,05 или −0,03; ноль пишем без знака
    if round(x, digits) == 0:
        return num(0, digits)
    return f"{x:+.{digits}f}".replace(".", ",").replace("-", "−")


def _text_on(rgba):
    # цвет текста поверх заливки: белый на тёмном, тёмный на светлом
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def _wrap(label, width):
    return "\n".join(textwrap.wrap(str(label), width, break_long_words=False)) or str(label)


def _legend_head(fig, ax, title):
    # легенда над графиком слева; заголовок стоит над ней, чтобы они не наезжали друг на друга
    handles, names = ax.get_legend_handles_labels()
    legend = fig.legend(handles, names, loc="outside upper left", ncols=len(names), title=title, alignment="left",
                        handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2, borderpad=0.1)
    legend.get_title().set_fontsize(14)
    legend.get_title().set_fontweight("bold")


def _head(fig, ax, own_fig, title, note):
    # заголовок сверху слева; строка «как читать» снизу слева мелким серым
    if own_fig:
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
        if note:
            width = int(fig.get_figwidth() * 11.5)     # сколько знаков помещается в строку
            note = "\n".join(_wrap(line, width) for line in note.split("\n"))
            fig.supxlabel(note, x=0.01, ha="left", fontsize=11, color=GRAY)
    elif title:
        ax.set_title(title)


# ------------------------------------------------------------------ 1. сравнение моделей
def compare_models(df, value, model="model", hue=None, panel=None, title=None, xlabel=None,
                   order=None, highlight=None, values=None, digits=2, xlim=None, note=None, figsize=None):
    """Точечный график: строка = модель, точка = среднее по запускам, отрезок = ± отклонение."""
    # панели: по списку метрик или по значениям столбца panel
    if isinstance(value, (list, tuple)):
        panels = [(df, v) for v in value]
        heads = [None] * len(value)
        xlabels = list(xlabel) if isinstance(xlabel, (list, tuple)) else list(value)
    elif panel is not None:
        keys = list(pd.unique(df[panel]))
        panels = [(df[df[panel] == k], value) for k in keys]
        heads = [pretty(k) for k in keys]
        xlabels = [xlabel or value] * len(keys)
    else:
        panels, heads, xlabels = [(df, value)], [None], [xlabel or value]

    hues = list(pd.unique(df[hue])) if hue else [None]
    colors = series_colors(hues) if hue else {None: BLUE}
    if order is None:   # от лучшей к худшей по первой панели
        first, col = panels[0]
        order = first.groupby(model, sort=False)[col].mean().sort_values(ascending=False).index.tolist()
    n = len(order)
    ypos = {m: n - 1 - i for i, m in enumerate(order)}             # лучшая сверху
    shift = np.linspace(0.19, -0.19, len(hues)) if len(hues) > 1 else [0.0]
    if values is None:
        values = len(panels) == 1
    many_runs = False

    with style():
        row_h = 0.42 if len(hues) == 1 else 0.56
        fig, axes = plt.subplots(1, len(panels), sharey=True, sharex=panel is not None, squeeze=False,
                                 figsize=figsize or (WIDTH, row_h * n + 1.3))
        for ax, (data, col), head, xl in zip(axes[0], panels, heads, xlabels):
            lo, hi = np.inf, -np.inf
            for k, h in enumerate(hues):
                part = data if h is None else data[data[hue] == h]
                runs = part.groupby(model, sort=False)[col].apply(list)
                for m in order:
                    if m not in runs.index:
                        continue
                    mean, std, v = _mean_std(runs[m])
                    if not np.isfinite(mean):
                        continue
                    y = ypos[m] + shift[k]
                    if len(v) > 1:
                        many_runs = True
                        ax.plot([mean - std, mean + std], [y, y], color=colors[h], lw=2.2,
                                solid_capstyle="round", zorder=2)
                        ax.scatter(v, [y] * len(v), s=16, color=colors[h], alpha=0.45, linewidths=0, zorder=2)
                    ax.scatter([mean], [y], s=95, color=colors[h], marker=MARKERS[k], edgecolors="white",
                               linewidths=1.6, zorder=3, label=pretty(h) if m == order[0] and h is not None else None)
                    if values:
                        ax.text(1.03, y, _mean_pm(mean, std, digits), transform=ax.get_yaxis_transform(),
                                ha="left", va="center", fontsize=12 if len(hues) == 1 else 10.5)
                    lo, hi = min(lo, mean - std), max(hi, mean + std)
            if highlight in ypos:
                ax.axhspan(ypos[highlight] - 0.5, ypos[highlight] + 0.5, color="#f1f1f1", zorder=0)
            pad = 0.06 * (hi - lo) if hi > lo else 0.05
            if xlim is not None:
                ax.set_xlim(xlim)
            elif panel is not None:      # одна метрика на всех панелях: общая шкала
                ax.update_datalim([(lo - pad, 0), (hi + pad, 0)]); ax.autoscale_view(scaley=False)
            else:
                ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-0.6, n - 0.4)
            ax.set_xlabel(xl)
            if head:
                ax.set_title(head, fontsize=13)
            comma_axis(ax.xaxis)
            ax.spines["left"].set_visible(False)
        ax0 = axes[0, 0]
        ax0.set_yticks(range(n), order[::-1])
        for label in ax0.get_yticklabels():
            if label.get_text() == str(highlight):
                label.set_fontweight("bold")
        if hue:
            _legend_head(fig, ax0, title)
            title = None
        if note is None:
            note = "крупная точка: среднее по запускам; отрезок: ± отклонение; мелкие точки: запуски" \
                if many_runs else ""
        _head(fig, ax0, True, title, note)
    return fig


# ------------------------------------------------------------------ 2. кривая обучения
def learning_curve(df, x, value, series=None, title=None, xlabel=None, ylabel=None, log_x=True,
                   x_percent=None, digits=2, ylim=None, labels=True, note=None, ax=None, figsize=None):
    """Линия = среднее по запускам, полоса = ± отклонение, мелкие точки = отдельные запуски."""
    names = list(pd.unique(df[series])) if series else [None]
    colors = series_colors(names) if series else {None: BLUE}
    xs = np.sort(df[x].unique())
    own_fig = ax is None
    with style():
        if own_fig:
            fig, ax = plt.subplots(figsize=figsize or (WIDTH, 3.9))
        fig = ax.figure
        stats = {}
        for k, s in enumerate(names):
            part = df if s is None else df[df[series] == s]
            g = part.groupby(x)[value].agg(["mean", "std", "count"]).reindex(xs)
            g["std"] = g["std"].fillna(0.0)
            stats[s] = g
            c = colors[s]
            ax.fill_between(xs, g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.16, linewidth=0)
            if g["count"].max() > 1:
                ax.scatter(part[x], part[value], s=14, color=c, alpha=0.45, linewidths=0, zorder=2)
            ax.plot(xs, g["mean"], color=c, marker=MARKERS[k], markersize=8.5, markeredgecolor="white",
                    markeredgewidth=1.6, zorder=3, label=pretty(s) if s is not None else None)
        if labels:
            # одна или две линии: число у каждой точки, у верхней линии над точкой, у нижней под точкой;
            # три линии и больше: число только у последней точки, иначе подписи налезают друг на друга
            top = max(names, key=lambda s: stats[s]["mean"].mean())
            for s in names:
                up = s == top
                means = stats[s]["mean"].dropna()
                if len(names) > 2:
                    ax.annotate(num(means.iloc[-1], digits), (means.index[-1], means.iloc[-1]), xytext=(10, 0),
                                textcoords="offset points", ha="left", va="center", fontsize=11.5)
                    continue
                for xv, mean in means.items():
                    ax.annotate(num(mean, digits), (xv, mean), xytext=(0, 11 if up else -11),
                                textcoords="offset points", ha="center",
                                va="bottom" if up else "top", fontsize=11.5)
        if log_x:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.minorticks_off()
        ax.set_xticks(xs)
        if x_percent is None:
            x_percent = xs.max() <= 1                        # доли 0,1 ... 1 показываем процентами
        if x_percent:
            ax.set_xticklabels([pct(v, 0) if xs.max() <= 1 else f"{v:g}%" for v in xs])
        else:
            ax.set_xticklabels([count(v) if float(v).is_integer() else num(v, 2) for v in xs])
        ax.margins(x=0.07, y=0.22 if labels and len(names) <= 2 else 0.08)
        if ylim is not None:
            ax.set_ylim(ylim)
        comma_axis(ax.yaxis)
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or value)
        ax.grid(axis="x", visible=False)
        if series and own_fig:
            _legend_head(fig, ax, title)
            title = None
        elif series:
            ax.legend(loc="best")
        if note is None:
            note = "линия: среднее по запускам; полоса: ± отклонение; мелкие точки: отдельные запуски"
        _head(fig, ax, own_fig, title, note)
    return fig


# ------------------------------------------------------------------ 3. таблица-теплокарта
def heatmap(table, std=None, delta_from=None, higher_is_better=True, title=None, xlabel=None, ylabel=None,
            digits=2, vmin=None, vmax=None, cmap=None, note=None, ax=None, figsize=None):
    """Таблица с числами в клетках; цвет = величина или разница со строкой delta_from."""
    vals = table.to_numpy(float)
    n_rows, n_cols = vals.shape
    sd = std.reindex(index=table.index, columns=table.columns).to_numpy(float) if std is not None else None
    if delta_from is not None:
        delta = vals - table.loc[delta_from].to_numpy(float)
        lim = np.nanmax(np.abs(delta)) or 1.0
        rgba = DIVERGING(Normalize(-lim, lim)(delta if higher_is_better else -delta))
        default_note = (f"под числом: разница со строкой «{delta_from}»\n"
                        "синее: лучше, красное: хуже, серое: так же")
    else:
        delta = None
        lo = np.nanmin(vals) if vmin is None else vmin
        hi = np.nanmax(vals) if vmax is None else vmax
        if cmap is None:     # больше = лучше: синяя шкала; больше = хуже: красная
            cmap = SEQUENTIAL if higher_is_better else SEQUENTIAL_BAD
        rgba = plt.get_cmap(cmap)(Normalize(lo, hi if hi > lo else lo + 1)(vals))
        default_note = ("чем темнее клетка, тем больше число" + ("" if higher_is_better else " (больше = хуже)")
                        + ("; ± отклонение по запускам" if sd is not None else ""))
    rgba = np.array(rgba)
    rgba[~np.isfinite(vals)] = mpl.colors.to_rgba(EMPTY_CELL)

    two_lines = delta is not None or sd is not None
    own_fig = ax is None
    with style():
        if own_fig:
            fig, ax = plt.subplots(figsize=figsize or (WIDTH, (0.66 if two_lines else 0.5) * n_rows + 1.5))
        fig = ax.figure
        ax.imshow(rgba, aspect="auto")
        for i in range(n_rows):
            for j in range(n_cols):
                v = vals[i, j]
                color = _text_on(rgba[i, j]) if np.isfinite(v) else GRAY
                if not two_lines or not np.isfinite(v):
                    ax.text(j, i, num(v, digits), ha="center", va="center", color=color, fontsize=13)
                    continue
                if delta is not None:
                    is_base = table.index[i] == delta_from
                    second = "база" if is_base else _signed(delta[i, j], digits)
                else:
                    second = f"± {num(sd[i, j], digits)}" if np.isfinite(sd[i, j]) else ""
                ax.text(j, i - 0.14, num(v, digits), ha="center", va="center", color=color, fontsize=13,
                        fontweight="bold")
                ax.text(j, i + 0.24, second, ha="center", va="center", color=color, fontsize=10.5)
        # белые промежутки между клетками вместо рамок
        ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", linewidth=2.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(n_cols), [_wrap(pretty(c), 11) for c in table.columns])
        ax.set_yticks(range(n_rows), [_wrap(r, 24) for r in table.index])
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        for side in ax.spines.values():
            side.set_visible(False)
        if delta_from is not None:
            for label in ax.get_yticklabels():
                if label.get_text().replace("\n", " ") == str(delta_from):
                    label.set_fontweight("bold")
        ax.set_xlabel(xlabel or "", labelpad=8)
        ax.set_ylabel(ylabel or "")
        _head(fig, ax, own_fig, title, default_note if note is None else note)
    return fig


# ------------------------------------------------------------------ 4. матрица ошибок
def _as_fake(values):
    # приводим метки к 0 и 1: 1 = fake
    v = np.asarray(values)
    if v.dtype.kind in "OUST":
        return (v.astype(str) == "fake").astype(int)
    return v.astype(int)


def confusion(y_true=None, y_pred=None, matrix=None, title=None, note=None, ax=None, figsize=None):
    """Матрица ошибок 2x2. Строки: что на самом деле (real, fake). Столбцы: ответ модели (real, fake)."""
    if matrix is None:
        t, p = _as_fake(y_true), _as_fake(y_pred)
        matrix = [[np.sum((t == 0) & (p == 0)), np.sum((t == 0) & (p == 1))],
                  [np.sum((t == 1) & (p == 0)), np.sum((t == 1) & (p == 1))]]
    m = np.asarray(matrix, float)
    share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)        # доля внутри своей строки
    roles = [["верно", "ложная тревога"], ["пропуск", "верно"]]
    of_what = ["настоящих", "подделок"]
    own_fig = ax is None
    with style():
        if own_fig:
            fig, ax = plt.subplots(figsize=figsize or (6.6, 4.3))
        fig = ax.figure
        rgba = SEQUENTIAL(Normalize(0, 1)(share))
        ax.imshow(rgba, aspect="auto")
        for i in range(2):
            for j in range(2):
                color = _text_on(rgba[i, j])
                ax.text(j, i - 0.27, roles[i][j], ha="center", va="center", color=color, fontsize=12)
                ax.text(j, i, count(m[i, j]), ha="center", va="center", color=color, fontsize=21, fontweight="bold")
                ax.text(j, i + 0.27, f"{pct(share[i, j])} {of_what[i]}", ha="center", va="center",
                        color=color, fontsize=12)
        # цветная полоса слева: класс строки, цвета как в части 1
        for i, label in enumerate(["real", "fake"]):
            ax.plot([-0.535, -0.535], [i - 0.44, i + 0.44], color=PLOT_COLOR[label], linewidth=7,
                    solid_capstyle="butt", clip_on=False)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(1.5, -0.5)
        ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
        ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks([0, 1], ["настоящее (real)", "подделка (fake)"])
        ax.set_yticks([0, 1], ["настоящее\n(real)", "подделка\n(fake)"])
        ax.tick_params(axis="y", pad=22)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("ответ модели", labelpad=8)
        ax.set_ylabel("на самом деле")
        for side in ax.spines.values():
            side.set_visible(False)
        if note is None:
            note = "в клетке: число лиц и доля от своей строки"
        _head(fig, ax, own_fig, title, note)
    return fig


# ------------------------------------------------------------------ 5. сетка лиц
def face_grid(images, labels, scores, attrs=None, ncols=4, title=None, score_name="балл", digits=2,
              note=None, figsize=None):
    """Лица в рамке цвета своего класса; над лицом метка и балл модели, под лицом атрибуты."""
    n = len(images)
    is_fake = _as_fake(labels)
    n_rows = int(np.ceil(n / ncols))
    lines = 0 if attrs is None else max(str(a).count("\n") + 1 for a in attrs)
    with style():
        cell = WIDTH / ncols
        fig, axes = plt.subplots(n_rows, ncols, squeeze=False,
                                 figsize=figsize or (WIDTH, n_rows * (cell * 0.94 + 0.36 + 0.21 * lines) + 0.75))
        for k, ax in enumerate(axes.ravel()):
            if k >= n:
                ax.axis("off")
                continue
            label = "fake" if is_fake[k] else "real"
            ax.imshow(images[k])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(PLOT_COLOR[label])
                side.set_linewidth(3.5)
            ax.set_title(f"{label}, {score_name} {num(scores[k], digits)}", loc="center", fontsize=12.5 if ncols <= 4 else 10.5, pad=6)
            if attrs is not None:
                ax.set_xlabel(str(attrs[k]), fontsize=11.5, labelpad=5)
        if note is None:
            note = (f"рамка: зелёная = настоящее лицо (real), оранжевая = подделка (fake)\n"
                    f"{score_name}: насколько модель уверена, что лицо подделано, от 0 до 1")
        _head(fig, axes[0, 0], True, title, note)
    return fig
