"""Рисунок графа перетворень: вершини — еквівалентні форми, ребра — кроки перетворення (розкриття дужок)."""
from __future__ import annotations

from forms import Exploration


def save_graph(ex: Exploration, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    forms = list(ex.forms.values())
    columns: dict[int, list] = {}
    for f in forms:
        columns.setdefault(f.depth, []).append(f)
    rows = max(len(c) for c in columns.values())
    texts = {f.key: f"{f.code}\n{f.text}\nвисота {f.height}, операцій {f.ops}" for f in forms}
    # півширина рамки в дюймах (шрифт 9 pt — приблизно 0.07 дюйма на символ)
    half = {k: 0.035 * max(len(s) for s in t.split("\n")) + 0.1 for k, t in texts.items()}
    col_w, row_h = 2 * max(half.values()) + 0.6, 0.95
    fig, ax = plt.subplots(figsize=(col_w * len(columns) + 0.4, row_h * rows + 0.6))

    pos = {}
    for depth, col in columns.items():
        for k, f in enumerate(col):
            pos[f.key] = (depth * col_w, -(k - (len(col) - 1) / 2) * row_h)
    best = ex.best.key
    seen = set()
    for a, b, label in ex.edges:
        if (a, b) in seen or a not in pos or b not in pos:
            continue
        seen.add((a, b))
        (x1, y1), (x2, y2) = pos[a], pos[b]
        if abs(x1 - x2) < 1e-9:
            # ребро між формами одного кроку (обидві знайдено за однакову кількість кроків):
            # дуга праворуч від стовпця
            rad = -0.5 if y2 < y1 else 0.5
            ax.annotate("", xy=(x2 + half[b] + 0.04, y2), xytext=(x1 + half[a] + 0.04, y1),
                        arrowprops=dict(arrowstyle="->", color="#999999", lw=0.9, ls="--",
                                        connectionstyle=f"arc3,rad={rad}"), zorder=1)
            continue
        ax.annotate("", xy=(x2 - half[b] - 0.04, y2), xytext=(x1 + half[a] + 0.04, y1),
                    arrowprops=dict(arrowstyle="->", color="#777777", lw=0.9), zorder=1)
    for f in forms:
        x, y = pos[f.key]
        ax.text(x, y, texts[f.key], ha="center", va="center", fontsize=9, zorder=3, linespacing=1.25,
                bbox=dict(boxstyle="round,pad=0.35", ec="#333333", lw=1.4 if f.key == best else 0.8,
                          fc="#d9ead3" if f.key == best else ("#fff2cc" if f.depth == 0 else "#cfe2f3")))
    for depth in columns:
        ax.text(depth * col_w, row_h * (rows / 2), f"крок {depth}" if depth else "вихідна форма",
                ha="center", va="bottom", fontsize=9, color="#555555")
    ax.set_xlim(-col_w / 2, col_w * (len(columns) - 0.5) + 0.4)
    ax.set_ylim(-row_h * rows / 2, row_h * rows / 2 + 0.3)
    ax.set_position((0, 0, 1, 1))
    ax.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)
