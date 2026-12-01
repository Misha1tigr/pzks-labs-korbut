"""Представлення розкладу: перелік кроків, текстова діаграма Ганта, рисунки розкладу та топології."""
from __future__ import annotations

from scheduler import Schedule, Step
from system import TOPOLOGIES, System

OP_NAMES = {"+": "додавання", "-": "віднімання", "*": "множення", "/": "ділення", "neg": "зміна знака"}
COLORS = {"+": "#d9ead3", "-": "#fff2cc", "*": "#cfe2f3", "/": "#f4cccc"}


def op_name(kind: str) -> str:
    return OP_NAMES.get(kind, f"функція {kind}")


def tacts(a: int, b: int) -> str:
    return f"такт {a}" if a == b else f"такти {a}–{b}"


def hop_tacts(step: Step, tact: int, tau: int) -> tuple[int, int]:
    """Реальні такти, які займає пересилання з номером tact у межах кроку обміну."""
    a = step.start + (tact - 1) * tau
    return a, a + tau - 1


# текст

def steps_listing(sch: Schedule) -> str:
    sysm = sch.system
    lines = []
    n = 0
    for st in sch.steps:
        if st.kind == "compute":
            n += 1
            work = "; ".join(f"{sysm.pe_name(pe)}: {t.text()}" for pe, t in sorted(st.work.items()))
            idle = [sysm.pe_name(k) for k in range(sysm.processors) if k not in st.work]
            tail = f"; простоюють: {', '.join(idle)}" if idle else ""
            lines.append(f"  {n:>2}. {tacts(st.start, st.end):<12} {op_name(st.op)} ({st.duration} т.): {work}{tail}")
        else:
            routes = describe_routes(st, sysm)
            when = tacts(st.start, st.end) if st.duration else "без витрат часу"
            lines.append(f"      {when:<12} обмін: {routes}")
    return "\n".join(lines)


def describe_routes(st: Step, sysm: System) -> str:
    """Пересилання кроку обміну, згруповані в маршрути одного значення: r2: ПЕ2→ПЕ1→ПЕ3."""
    chains: dict[str, list] = {}
    for h in sorted(st.hops, key=lambda h: h.tact):
        chains.setdefault(h.value, []).append(h)
    parts = []
    for value, hops in chains.items():
        paths = []
        for h in hops:  # з'єднуємо послідовні переходи в маршрути
            for p in paths:
                if p[-1][1] == h.src and p[-1][2] < h.tact:
                    p.append((h.src, h.dst, h.tact))
                    break
            else:
                paths.append([(h.src, h.dst, h.tact)])
        for p in paths:
            route = "→".join([sysm.pe_name(p[0][0])] + [sysm.pe_name(x[1]) for x in p])
            parts.append(f"{value}: {route}")
    return "; ".join(parts)


def text_gantt(sch: Schedule) -> str:
    """Діаграма по тактах: у рядку ПЕ — символ операції, ':' — крок обміну, '.' — простій;
    у рядку зв'язку a-b: '>' — пересилання a→b, '<' — b→a, 'x' — в обидва боки."""
    sysm, total = sch.system, sch.total
    if total == 0:
        return "  (операцій немає)"
    rows: dict[str, list[str]] = {sysm.pe_name(k): ["."] * total for k in range(sysm.processors)}
    link_rows = {(a, b): ["."] * total for a, b in sysm.links}
    for st in sch.steps:
        if st.kind == "compute":
            for pe, t in st.work.items():
                for x in range(st.start, st.end + 1):
                    rows[sysm.pe_name(pe)][x - 1] = t.symbol
        else:
            for k in range(sysm.processors):
                for x in range(st.start, st.end + 1):
                    rows[sysm.pe_name(k)][x - 1] = ":"
            for h in st.hops:
                key = (min(h.src, h.dst), max(h.src, h.dst))
                mark = ">" if h.src < h.dst else "<"
                a, b = hop_tacts(st, h.tact, sysm.transfer_time)
                for x in range(a, b + 1):
                    cur = link_rows[key][x - 1]
                    link_rows[key][x - 1] = mark if cur in (".", mark) else "x"
    labels = list(rows) + [f"{sysm.pe_name(a)}-{sysm.pe_name(b)}" for a, b in sysm.links]
    w = max(len(s) for s in labels + ["такт"]) + 2
    tens = "".join(str((x // 10) % 10) if x % 10 == 0 else " " for x in range(1, total + 1))
    ones = "".join(str(x % 10) for x in range(1, total + 1))
    out = [f"  {'':<{w}} {tens}"] if total >= 10 else []
    out.append(f"  {'такт':<{w}} {ones}")
    for name, cells in rows.items():
        out.append(f"  {name:<{w}} {''.join(cells)}")
    for (a, b), cells in link_rows.items():
        out.append(f"  {sysm.pe_name(a) + '-' + sysm.pe_name(b):<{w}} {''.join(cells)}")
    return "\n".join(out)


def utilisation(sch: Schedule) -> str:
    sysm = sch.system
    parts = []
    for k in range(sysm.processors):
        b = sch.busy(k)
        parts.append(f"{sysm.pe_name(k)} — {b} т. ({100 * b / sch.total:.0f}%)" if sch.total else f"{sysm.pe_name(k)} — 0")
    return "; ".join(parts)


# рисунки

def save_gantt(sch: Schedule, path: str, title: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    sysm, total = sch.system, max(sch.total, 1)
    rows = [sysm.pe_name(k) for k in range(sysm.processors)]
    rows += [f"зв'язок\n{sysm.pe_name(a)}–{sysm.pe_name(b)}" for a, b in sysm.links]
    link_index = {(a, b): sysm.processors + i for i, (a, b) in enumerate(sysm.links)}
    n_rows = len(rows)
    fig_w = min(max(6.0, 0.3 * total + 2.0), 11.0)
    fig_h = 0.62 * n_rows + 1.55
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    unit = (fig_w - 2.0) / total  # дюймів на такт — від цього залежить розмір підписів

    def y_of(r):
        return n_rows - 1 - r

    for st in sch.steps:
        if st.kind == "exchange" and st.duration:
            ax.add_patch(Rectangle((st.start - 1, -0.5), st.duration, n_rows, fc="#eeeeee", ec="none", zorder=0))
    for st in sch.steps:
        if st.kind == "compute":
            for pe, t in st.work.items():
                y = y_of(pe)
                ax.add_patch(Rectangle((st.start - 1, y - 0.36), st.duration, 0.72,
                                       fc=COLORS.get(t.kind, "#e6e6e6"), ec="#333333", lw=0.9, zorder=2))
                width_in = st.duration * unit
                text = t.text().replace(" ", "") if width_in > 0.55 else t.name
                size = 8.5 if width_in > 0.9 else (7.5 if width_in > 0.27 else 6)
                ax.text(st.start - 1 + st.duration / 2, y, text, ha="center", va="center", fontsize=size, zorder=3)
        elif st.duration:
            # зустрічні пересилання по одному зв'язку в одному такті малюються половинками клітинки
            shared: dict[tuple, int] = {}
            for h in st.hops:
                key = (min(h.src, h.dst), max(h.src, h.dst), h.tact)
                shared[key] = shared.get(key, 0) + 1
            for h in st.hops:
                r = link_index[(min(h.src, h.dst), max(h.src, h.dst))]
                a, b = hop_tacts(st, h.tact, sysm.transfer_time)
                y = y_of(r)
                upward = h.src < h.dst
                half = shared[(min(h.src, h.dst), max(h.src, h.dst), h.tact)] > 1
                y0, hgt = (y - 0.36, 0.72) if not half else ((y, 0.36) if upward else (y - 0.36, 0.36))
                ax.add_patch(Rectangle((a - 1, y0), b - a + 1, hgt, fc="#ead1dc", ec="#741b47",
                                       lw=0.9, hatch="///" if upward else "\\\\\\", zorder=2))
                label = f"{h.value} {h.src + 1}→{h.dst + 1}" if half else f"{h.value}\n{h.src + 1}→{h.dst + 1}"
                ax.text(a - 1 + (b - a + 1) / 2, y0 + hgt / 2, label, ha="center",
                        va="center", fontsize=(6 if half else 7) if unit > 0.27 else 5.5, zorder=3,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0, total)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.set_yticks([y_of(r) for r in range(n_rows)])
    ax.set_yticklabels(rows, fontsize=10)
    step = 1 if total <= 30 else (2 if total <= 60 else 5)
    ax.set_xticks([x + 0.5 for x in range(0, total, step)])
    ax.set_xticklabels([str(x + 1) for x in range(0, total, step)], fontsize=9)
    ax.set_xticks(range(total + 1), minor=True)
    ax.grid(axis="x", which="minor", color="#c8c8c8", lw=0.6)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("такти", fontsize=9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=10)
    from matplotlib.patches import Patch
    kinds = []
    for st in sch.steps:
        if st.kind == "compute" and st.op not in kinds:
            kinds.append(st.op)
    handles = [Patch(fc=COLORS.get(k, "#e6e6e6"), ec="#333333", label=f"{k} ({sysm.duration(k)} т.)")
               for k in sorted(kinds, key=lambda k: "+-*/".find(k) if k in "+-*/" else 9)]
    if any(st.kind == "exchange" and st.duration for st in sch.steps):
        handles.append(Patch(fc="#ead1dc", ec="#741b47", hatch="\\\\\\", label="пересилання"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16 - 0.2 / n_rows),
              ncol=len(handles), fontsize=9, frameon=False, handlelength=1.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_topology(system: System, path: str):
    import math

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = system.processors
    pos = {}
    if system.topology == "star":   # центр ПЕ1, периферійні ПЕ — нижче по колу
        pos[0] = (0.0, 0.1)
        m = p - 1
        for k in range(1, p):
            ang = math.radians(-90 + (k - 1 - (m - 1) / 2) * min(70, 300 / max(m, 1)))
            pos[k] = (1.15 * math.cos(ang), 0.1 + 1.15 * math.sin(ang))
    else:
        for k in range(p):
            ang = math.pi / 2 - 2 * math.pi * k / p
            pos[k] = (math.cos(ang), math.sin(ang) - 0.1)
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    cu = (0.0, 1.35)
    for a, b in system.links:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color="#444444", lw=1.8, zorder=1)
    for k, (x, y) in pos.items():
        ax.annotate("", xy=(x, y + 0.17), xytext=(cu[0], cu[1] - 0.2),
                    arrowprops=dict(arrowstyle="-|>", color="#999999", lw=0.8, ls="--"), zorder=0)
    for k, (x, y) in pos.items():
        ax.text(x, y, system.pe_name(k), ha="center", va="center", fontsize=11, fontweight="bold", zorder=3,
                bbox=dict(boxstyle="round,pad=0.45", fc="#cfe2f3" if k == system.hub_order[0] else "#fff2cc",
                          ec="#333333", lw=1.1))
    ax.text(*cu, "Пристрій управління (одна команда для всіх ПЕ)", ha="center", va="center", fontsize=8.5,
            zorder=3, bbox=dict(boxstyle="round,pad=0.35", fc="#eeeeee", ec="#777777", lw=1, ls="--"))
    ax.set_title(f"Топологія «{TOPOLOGIES[system.topology]}», P = {p}", fontsize=10)
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.35, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
