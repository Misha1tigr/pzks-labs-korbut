"""Параметри матричної паралельної комп'ютерної системи: процесорні елементи, топологія,
маршрути пересилань і час виконання операцій.

Матрична система — це ОКМД (SIMD) система: усі процесорні елементи (ПЕ) працюють під
керуванням одного пристрою управління, тому в кожен момент часу всі активні ПЕ виконують
одну й ту саму операцію над різними даними. Пам'ять у ПЕ локальна, тому проміжний результат,
обчислений одним ПЕ, потрапляє до іншого ПЕ лише пересиланням по зв'язках топології.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property

# Час виконання операцій у тактах (варіант завдання): + та - — 1 такт, * — 2 такти, / — 4 такти.
OP_TIME = {"+": 1, "-": 1, "*": 2, "/": 4}
# Операції, яких немає в завданні (на випадок довільного виразу): унарний мінус як віднімання,
# піднесення до степеня, залишок, ціле ділення, виклик функції та індексування — як ділення.
EXTRA_TIME = {"neg": 1, "^": 4, "%": 4, "//": 4, "[]": 4, "call": 4}

TOPOLOGIES = {
    "star": "зірка",
    "full": "повнозв'язна",
    "ring": "кільце",
    "line": "лінійка",
}


def links_of(topology: str, p: int) -> list[tuple[int, int]]:
    """Зв'язки (ребра графа системи) між ПЕ з номерами 0..p-1."""
    if topology == "star":          # ПЕ1 — центр, з'єднаний з усіма іншими ПЕ
        return [(0, k) for k in range(1, p)]
    if topology == "full":
        return [(i, j) for i in range(p) for j in range(i + 1, p)]
    if topology == "line":
        return [(k, k + 1) for k in range(p - 1)]
    if topology == "ring":
        return [(k, k + 1) for k in range(p - 1)] + ([(p - 1, 0)] if p > 2 else [])
    raise ValueError(f"невідома топологія: {topology}")


@dataclass(frozen=True)
class System:
    processors: int = 3
    topology: str = "star"
    transfer_time: int = 1                      # тактів на пересилання одного числа по одному зв'язку
    op_time: dict = field(default_factory=lambda: dict(OP_TIME))

    def __post_init__(self):
        if self.processors < 1:
            raise ValueError("кількість процесорів має бути додатною")
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"невідома топологія: {self.topology}")

    def __hash__(self):
        return hash((self.processors, self.topology, self.transfer_time, tuple(sorted(self.op_time.items()))))

    # ------------------------------------------------------------ опис
    @property
    def name(self) -> str:
        return (f"матрична система, P = {self.processors}, топологія «{TOPOLOGIES[self.topology]}», "
                f"пересилання — {self.transfer_time} такт(и)")

    @staticmethod
    def pe_name(k: int) -> str:
        return f"ПЕ{k + 1}"

    def duration(self, kind: str) -> int:
        if kind in self.op_time:
            return self.op_time[kind]
        return EXTRA_TIME.get(kind, EXTRA_TIME["call"])

    # ------------------------------------------------------------ граф зв'язків
    @cached_property
    def links(self) -> list[tuple[int, int]]:
        return links_of(self.topology, self.processors)

    @cached_property
    def neighbours(self) -> dict[int, list[int]]:
        nb = {k: [] for k in range(self.processors)}
        for a, b in self.links:
            nb[a].append(b)
            nb[b].append(a)
        return {k: sorted(v) for k, v in nb.items()}

    @cached_property
    def paths(self) -> dict[tuple[int, int], tuple[int, ...]]:
        """Найкоротші маршрути між усіма парами ПЕ (пошук у ширину)."""
        out = {}
        for src in range(self.processors):
            prev = {src: None}
            queue = deque([src])
            while queue:
                u = queue.popleft()
                for v in self.neighbours[u]:
                    if v not in prev:
                        prev[v] = u
                        queue.append(v)
            for dst in prev:
                path, x = [], dst
                while x is not None:
                    path.append(x)
                    x = prev[x]
                out[src, dst] = tuple(reversed(path))
        return out

    def distance(self, a: int, b: int) -> int:
        return len(self.paths[a, b]) - 1

    @cached_property
    def hub_order(self) -> list[int]:
        """ПЕ, впорядковані від «найближчого до всіх» (центр зірки) до найвіддаленішого."""
        return sorted(range(self.processors),
                      key=lambda k: (sum(self.distance(k, j) for j in range(self.processors)), k))

    def describe_links(self) -> str:
        if not self.links:
            return "зв'язків немає (один ПЕ)"
        return ", ".join(f"{self.pe_name(a)}–{self.pe_name(b)}" for a, b in self.links)

    def distance_table(self) -> str:
        names = [self.pe_name(k) for k in range(self.processors)]
        w = max(len(n) for n in names) + 1
        lines = [" " * (w + 2) + "".join(n.rjust(w) for n in names)]
        for a in range(self.processors):
            lines.append(f"  {names[a]:<{w}}" + "".join(str(self.distance(a, b)).rjust(w)
                                                     for b in range(self.processors)))
        return "\n".join(lines)
