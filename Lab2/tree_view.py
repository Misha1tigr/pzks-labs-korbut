"""Представлення дерева паралельної форми: ярусна таблиця, текстове дерево, рисунок."""
from __future__ import annotations

from expr_ast import children, height, label


def _columns(tree) -> list[tuple[str, list[tuple[int, str]]]]:
    """Листки зліва направо; для кожного — ланцюжок предків (ярус, операція) знизу вгору."""
    cols = []

    def walk(n, ancestors):
        ch = children(n)
        if not ch:
            cols.append((label(n), ancestors))
            return
        here = [(height(n), label(n))] + ancestors
        for c in ch:
            walk(c, here)

    walk(tree, [])
    return cols


def level_rows(tree) -> list[list[str]]:
    """Таблиця як у пам'ятці: рядок 0 — операнди, рядок k — операція ярусу ≤ k,
    до якої на цей момент «дійшов» кожен операнд."""
    cols = _columns(tree)
    rows = []
    for level in range(height(tree) + 1):
        row = []
        for leaf, chain in cols:
            cell = leaf
            for lvl, op in chain:
                if lvl <= level:
                    cell = op
            row.append(cell)
        rows.append(row)
    return rows


def level_table(tree) -> str:
    rows = level_rows(tree)
    width = max(len(c) for r in rows for c in r)
    lines = []
    for k, row in enumerate(rows):
        head = "операнди" if k == 0 else f"ярус {k}"
        lines.append(f"  {head:>9} | " + " ".join(c.center(width) for c in row))
    return "\n".join(lines)


def ascii_tree(tree) -> str:
    lines = []

    def walk(n, prefix: str, last: bool, root: bool):
        ch = children(n)
        mark = "" if root else ("└── " if last else "├── ")
        info = f"   [ярус {height(n)}]" if ch else ""
        lines.append(f"{prefix}{mark}{label(n)}{info}")
        sub = prefix + ("" if root else ("    " if last else "│   "))
        for k, c in enumerate(ch):
            walk(c, sub, k == len(ch) - 1, False)

    walk(tree, "  ", True, True)
    return "\n".join(lines)


def save_image(tree, path: str, title: str | None = None):
    """Рисунок дерева: по вертикалі — яруси (знизу операнди), по горизонталі — операнди."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos: dict[int, tuple[float, int]] = {}
    nodes = []
    counter = [0]

    def place(n) -> float:
        ch = children(n)
        if not ch:
            x = counter[0]
            counter[0] += 1
        else:
            xs = [place(c) for c in ch]
            x = (xs[0] + xs[-1]) / 2
        pos[id(n)] = (x, height(n))
        nodes.append(n)
        return x

    place(tree)
    leaves, levels = counter[0], height(tree)
    fig_w = max(4.0, 0.75 * leaves + 1.6)
    fig_h = max(2.4, 0.95 * (levels + 1) + 0.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for lvl in range(levels + 1):
        ax.axhline(lvl, color="#d0d0d0", lw=0.8, ls="--", zorder=0)
        ax.text(-0.9, lvl, "операнди" if lvl == 0 else f"ярус {lvl}", ha="right", va="center",
                fontsize=9, color="#555555")
    for n in nodes:
        x, y = pos[id(n)]
        for c in children(n):
            cx, cy = pos[id(c)]
            ax.plot([x, cx], [y, cy], color="#444444", lw=1.1, zorder=1)
    for n in nodes:
        x, y = pos[id(n)]
        is_op = bool(children(n))
        text = label(n)
        ax.text(x, y, text, ha="center", va="center", zorder=3,
                fontsize=11 if len(text) < 4 else 9, fontweight="bold" if is_op else "normal",
                bbox=dict(boxstyle="circle,pad=0.3" if is_op and len(text) < 3 else "round,pad=0.3",
                          fc="#cfe2f3" if is_op else "#fff2cc", ec="#333333", lw=1))
    if title:
        ax.set_title(title, fontsize=10)
    ax.set_xlim(-2.6, max(leaves - 0.4, 1))
    ax.set_ylim(-0.6, levels + 0.6)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
