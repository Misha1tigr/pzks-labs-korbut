"""Пошук множини еквівалентних форм виразу та вибір найкращої з них.

Кожна форма — це вершина графа, ребро — один крок перетворення:
  D — розкриття дужок за дистрибутивним законом (distributive.moves, варіант ЛР4);
  A — винесення спільного множника за дужки (factoring.moves, перенесено з ЛР3).
Основний режим ЛР4 використовує лише кроки D. Комбінований режим (D + A) дозволяє чергувати
розкриття та винесення, як у прикладі з пам'ятки (код 4DktxAa).
Граф обходиться в ширину, тож номер ярусу обходу дорівнює кількості кроків, а до кожної
форми знаходиться найкоротша послідовність перетворень. Однакові форми розпізнаються за
канонічним записом. Якщо форм стає більше за limit, обхід продовжується як променевий пошук:
на кожен наступний ярус переходять лише beam найкращих нових форм.
Якість форми оцінюється деревом паралельної форми з ЛР2: спершу висота (час обчислення
на необмеженій кількості процесорів), потім кількість операцій.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import distributive
import factoring
from factoring import Move, canon
from lab2_bridge import build, count_ops, height, to_str

LIMIT = 3000
BEAM = 40
MAX_DEPTH = 12          # обмеження глибини для комбінованого режиму (граф D + A має цикли)
LAWS = {"D": distributive.moves, "A": factoring.moves}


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
    terminal: bool = False   # з форми не виходить жодного кроку (для режиму D — дужок для розкриття немає)

    @property
    def text(self) -> str:
        return to_str(self.node)

    @property
    def code(self) -> str:
        """Код форми як у пам'ятці: кількість кроків, далі закон (D — розкриття, A — винесення)
        і що розкривалось чи виносилось на кожному кроці, наприклад 4DktxAa."""
        if not self.steps:
            return "0"
        out, law = [str(self.depth)], None
        for m in self.steps:
            if m.law != law:
                out.append(m.law)
                law = m.law
            out.append(short(m.label))
        return "".join(out)

    @property
    def rank(self):
        """Ключ порівняння форм: висота, кількість операцій, кількість кроків, довжина запису."""
        return self.height, self.ops, self.depth, len(self.text), self.number


def short(label: str) -> str:
    """a -> a, (b - 2) -> (b - 2), /b -> /b, b·f -> [b·f], ÷e -> [÷e]."""
    if "·" not in label and (label.isidentifier() or label[0] in "(/"):
        return label
    return f"[{label}]"


def make_form(node, depth: int, steps: list[Move], parent: str | None, number: int) -> Form:
    tree = build(node)
    return Form(node, canon(node), depth, steps, parent, tree, height(tree), count_ops(tree), number)


@dataclass
class Exploration:
    forms: dict[str, Form]              # у порядку знаходження (обхід у ширину)
    edges: list[tuple[str, str, str]]   # (форма, форма, що розкрито / винесено)
    exhaustive: bool                    # True — знайдено всі форми (повний перебір)
    laws: str = "D"

    @property
    def source(self) -> Form:
        return next(iter(self.forms.values()))

    @property
    def best(self) -> Form:
        return min(self.forms.values(), key=lambda f: f.rank)

    @property
    def fewest_ops(self) -> Form:
        return min(self.forms.values(), key=lambda f: (f.ops, f.height, f.depth, len(f.text), f.number))

    @property
    def expanded(self) -> Form | None:
        """Повністю розкрита форма: перша знайдена форма, у якій більше немає кроків (режим D)."""
        return next((f for f in self.forms.values() if f.terminal), None)

    def ranked(self) -> list[Form]:
        return sorted(self.forms.values(), key=lambda f: f.rank)

    def chain(self, form: Form) -> list[Form]:
        out = [form]
        while out[-1].parent is not None:
            out.append(self.forms[out[-1].parent])
        return out[::-1]


def explore(root, laws: str = "D", limit: int = LIMIT, beam: int = BEAM,
            max_depth: int | None = None) -> Exploration:
    if max_depth is None:
        max_depth = MAX_DEPTH if len(laws) > 1 else 10 ** 9
    generators = [LAWS[law] for law in laws]
    start = make_form(root, 0, [], None, 1)
    forms = {start.key: start}
    edges = []
    frontier, exhaustive = [start], True
    while frontier:
        if frontier[0].depth >= max_depth:
            exhaustive = False
            break
        new = []
        for form in frontier:
            outgoing = 0
            for gen in generators:
                for mv in gen(form.node):
                    key = canon(mv.result)
                    if key == form.key:
                        continue
                    outgoing += 1
                    edges.append((form.key, key, mv.label))
                    if key in forms:
                        continue
                    child = make_form(mv.result, form.depth + 1, form.steps + [mv], form.key, len(forms) + 1)
                    forms[key] = child
                    new.append(child)
            form.terminal = outgoing == 0
        if len(forms) > limit:
            exhaustive = False
            new.sort(key=lambda f: f.rank)
            new = new[:beam]
        frontier = new
    return Exploration(forms, edges, exhaustive, laws)
