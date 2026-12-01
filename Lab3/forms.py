"""Пошук множини еквівалентних форм виразу та вибір найкращої з них.

Кожна форма — це вершина графа, ребро — один крок винесення спільного множника
(factoring.moves). Граф обходиться в ширину, тож номер ярусу обходу дорівнює кількості
кроків, а до кожної форми знаходиться найкоротша послідовність перетворень.
Якщо форм стає більше за limit, обхід продовжується як променевий пошук: на кожен
наступний ярус переходять лише beam найкращих нових форм.
Якість форми оцінюється деревом паралельної форми з ЛР2: спершу висота (час обчислення
на необмеженій кількості процесорів), потім кількість операцій.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from factoring import Move, canon, moves
from lab2_bridge import build, count_ops, height, to_str

LIMIT = 3000
BEAM = 40


@dataclass
class Form:
    node: object
    key: str
    depth: int
    steps: list[Move] = field(default_factory=list)
    parent: str | None = None
    tree: object = None
    height: int = 0
    ops: int = 0
    number: int = 0

    @property
    def text(self) -> str:
        return to_str(self.node)

    @property
    def code(self) -> str:
        """Код форми як у пам'ятці: кількість кроків, «A» (асоціативний закон) і що винесено."""
        if not self.steps:
            return "0"
        return f"{self.depth}A" + "".join(short(m.label) for m in self.steps)

    @property
    def rank(self):
        return self.height, self.ops, len(self.text), self.number


def short(label: str) -> str:
    """a -> a, (b - 2) -> (b - 2), /b -> /b, b·f -> [b·f]."""
    if "·" not in label and (label.isidentifier() or label[0] in "(/"):
        return label
    return f"[{label}]"


def make_form(node, depth: int, steps: list[Move], parent: str | None, number: int) -> Form:
    tree = build(node)
    return Form(node, canon(node), depth, steps, parent, tree, height(tree), count_ops(tree), number)


@dataclass
class Exploration:
    forms: dict[str, Form]              # у порядку знаходження (обхід у ширину)
    edges: list[tuple[str, str, str]]   # (форма, форма, що винесено)
    exhaustive: bool                    # True — знайдено всі форми (повний перебір)

    @property
    def source(self) -> Form:
        return next(iter(self.forms.values()))

    @property
    def best(self) -> Form:
        return min(self.forms.values(), key=lambda f: f.rank)

    @property
    def fewest_ops(self) -> Form:
        return min(self.forms.values(), key=lambda f: (f.ops, f.height, len(f.text), f.number))

    def ranked(self) -> list[Form]:
        return sorted(self.forms.values(), key=lambda f: f.rank)

    def chain(self, form: Form) -> list[Form]:
        out = [form]
        while out[-1].parent is not None:
            out.append(self.forms[out[-1].parent])
        return out[::-1]


def explore(root, limit: int = LIMIT, beam: int = BEAM) -> Exploration:
    start = make_form(root, 0, [], None, 1)
    forms = {start.key: start}
    edges = []
    frontier, exhaustive = [start], True
    while frontier:
        new = []
        for form in frontier:
            for mv in moves(form.node):
                key = canon(mv.result)
                edges.append((form.key, key, mv.label))
                if key in forms:
                    continue
                child = make_form(mv.result, form.depth + 1, form.steps + [mv], form.key, len(forms) + 1)
                forms[key] = child
                new.append(child)
        if len(forms) > limit:
            exhaustive = False
            new.sort(key=lambda f: f.rank)
            new = new[:beam]
        frontier = new
    return Exploration(forms, edges, exhaustive)
