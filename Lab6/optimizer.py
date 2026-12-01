"""Вибір оптимальної форми арифметичного виразу для заданої паралельної системи.

Вхідні дані — множина еквівалентних форм, отримана програмами ЛР2–ЛР4:
  ЛР2 — вихідна (нормалізована) форма та її дерево паралельної форми мінімальної висоти;
  ЛР3 — форми, отримані винесенням спільного множника за дужки (асоціативний закон, кроки A);
  ЛР4 — форми, отримані розкриттям дужок (дистрибутивний закон, кроки D), а також форми
        комбінованого пошуку, де розкриття чергується з винесенням (кроки D і A).
Кожна форма перетворюється на дерево паралельної форми (ЛР2) і моделюється на системі (ЛР5).

1. Вибір з множини (select). Для кожної форми обчислюється нижня межа часу (критичний шлях та
   ОКМД-межа), форми впорядковуються за нею, і для них виконується швидке моделювання (три стратегії
   вибору команди без перебору). Форми, нижня межа яких більша за найкращий уже знайдений час,
   моделювати не потрібно — вони гарантовано гірші. Найкращі за швидкою оцінкою форми уточнюються
   повним моделюванням ЛР5 з перебором послідовностей команд (метод гілок і меж).
2. Направлений пошук (directed_search). Дерево ЛР2 — лише одне з дерев форми: елементи кожної
   n-арної суми чи добутку можна переставляти й групувати інакше (комутативний і асоціативний закони,
   модуль variants). Пошук починається з кількох дерев, побудованих під архітектуру системи, і далі
   йде локальним спуском: на кожному кроці перебираються всі сусідні дерева (обмін двох елементів
   групи або поворот вузла) і робиться крок до найкращого, поки час виконання зменшується.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from forms import BEAM, LIMIT, Exploration, Form, explore
from lab2_bridge import PROD_RULES, SUM_RULES, Sum, count_ops, height, to_str
from scheduler import Schedule, extract_tasks, simulate
from system import System
from variants import (build_variant, canonical, chains_shape, fresh, greedy_shape, groups, lab2_shape, moves,
                      node_at, sign_shape)

REFINE_MARGIN = 2       # повне моделювання — для форм, швидка оцінка яких не більше ніж на 2 такти гірша
REFINE_MAX = 16         # … але не більше ніж для 16 форм
SEARCH_EVALS = 3000     # обмеження кількості оцінок дерев під час направленого пошуку
SEARCH_STARTS = 2       # з кількох найкращих початкових дерев запускається спуск
FINAL_FULL = 3          # скільки найкращих дерев пошуку уточнюється повним моделюванням

ORIGINS = {"S": "ЛР2", "A": "ЛР3", "D": "ЛР4", "AD": "ЛР3, ЛР4", "DA": "ЛР3+4"}
START_NAMES = {
    "lab2": "дерево ЛР2 (мінімальна висота)",
    "time": "мінімальний критичний шлях у тактах",
    "sign": "групування однотипних операцій",
    "chains": "ланцюжки по ПЕ",
}


# оцінка дерева

class Evaluator:
    """Моделювання дерев на системі з кешем: однакові дерева моделюються один раз."""

    def __init__(self, system: System):
        self.system = system
        self._fast: dict[str, Schedule] = {}
        self._full: dict[str, Schedule] = {}
        self.fast_runs = 0
        self.full_runs = 0

    @staticmethod
    def key(tree) -> str:
        return to_str(tree, full=True)

    def fast(self, tree) -> Schedule:
        k = self.key(tree)
        if k not in self._fast:
            self.fast_runs += 1
            self._fast[k] = simulate(tree, self.system, search=False)
        return self._fast[k]

    def full(self, tree) -> Schedule:
        k = self.key(tree)
        if k not in self._full:
            self.full_runs += 1
            self._full[k] = simulate(tree, self.system)
        return self._full[k]

    def lower_bound(self, tree) -> tuple[int, int, int]:
        """(T1, критичний шлях, ОКМД-межа) — без моделювання."""
        tasks = extract_tasks(tree, self.system)
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t.kind] = counts.get(t.kind, 0) + 1
        p = self.system.processors
        simd = sum(-(-n // p) * self.system.duration(k) for k, n in counts.items())
        return sum(t.duration for t in tasks), max((t.priority for t in tasks), default=0), simd


@dataclass
class Candidate:
    """Дерево однієї форми виразу та результати його моделювання."""
    number: int
    code: str                    # код форми (ЛР3–4) або назва варіанта дерева
    origin: str                  # з якої роботи форма
    node: object                 # нормалізована форма
    tree: object                 # дерево паралельної форми (без спільних вузлів)
    t1: int = 0
    critical: int = 0
    simd: int = 0
    fast: Schedule | None = None
    full: Schedule | None = None
    shapes: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return to_str(self.node)

    @property
    def tree_text(self) -> str:
        return to_str(self.tree, full=True)

    @property
    def height(self) -> int:
        return height(self.tree)

    @property
    def ops(self) -> int:
        return count_ops(self.tree)

    @property
    def bound(self) -> int:
        return max(self.critical, self.simd)

    @property
    def schedule(self) -> Schedule | None:
        return self.full or self.fast

    @property
    def tp(self) -> int | None:
        return self.schedule.total if self.schedule else None

    @property
    def rank(self):
        """Критерій оптимальності: мінімум Tp; за рівності — менше операцій (T1), менше часу на обміни,
        менше кроків, коротший запис."""
        s = self.schedule
        return (s.total, s.sequential, s.exchange_time, s.compute_steps, len(self.tree_text), self.number)


def make_candidate(ev: Evaluator, number: int, code: str, origin: str, node, tree, shapes=None) -> Candidate:
    tree = fresh(tree)
    t1, cp, simd = ev.lower_bound(tree)
    return Candidate(number, code, origin, node, tree, t1, cp, simd, shapes=dict(shapes or {}))


# множина форм

@dataclass
class FormSet:
    forms: list[tuple[Form, str]]        # (форма, походження) у порядку нумерації
    explorations: dict[str, Exploration]  # "A" (ЛР3), "D" (ЛР4), "DA" (комбінований пошук ЛР4)

    def count(self, laws: str) -> int:
        return len(self.explorations[laws].forms)

    @property
    def exhaustive(self) -> bool:
        return all(ex.exhaustive for ex in self.explorations.values())

    @property
    def min_height(self) -> Form:
        """Найкраща форма за критерієм ЛР3–4: мінімальна висота дерева, далі — мінімум операцій."""
        return min((f for f, _ in self.forms), key=lambda f: (f.height, f.ops, f.depth, len(f.text)))


def form_set(normalized, limit: int = LIMIT, beam: int = BEAM) -> FormSet:
    """Об'єднання множин форм ЛР3 (A), ЛР4 (D) та комбінованого пошуку (D + A)."""
    exps = {laws: explore(normalized, laws, limit, beam) for laws in ("A", "D", "DA")}
    in_a, in_d = set(exps["A"].forms), set(exps["D"].forms)
    source_key = exps["DA"].source.key
    out, seen = [], set()
    for laws in ("DA", "A", "D"):
        for key, form in exps[laws].forms.items():
            if key in seen:
                continue
            seen.add(key)
            if key == source_key:
                origin = ORIGINS["S"]
            else:
                origin = ORIGINS["AD" if key in in_a and key in in_d else "A" if key in in_a
                                 else "D" if key in in_d else "DA"]
            out.append((form, origin))
    return FormSet(out, exps)


# вибір з множини

@dataclass
class Selection:
    candidates: list[Candidate]
    best: Candidate
    source: Candidate
    min_height: Candidate
    pruned: int                      # форм, відкинутих за нижньою межею без моделювання
    refined: int                     # форм, уточнених повним моделюванням

    def ranked(self) -> list[Candidate]:
        return sorted((c for c in self.candidates if c.schedule), key=lambda c: c.rank)


def select(fs: FormSet, ev: Evaluator, margin: int = REFINE_MARGIN, refine_max: int = REFINE_MAX) -> Selection:
    cands = [make_candidate(ev, k, f.code, origin, f.node, f.tree) for k, (f, origin) in enumerate(fs.forms, 1)]
    best_fast, pruned = None, 0
    for c in sorted(cands, key=lambda c: (c.bound, c.t1, c.number)):
        if best_fast is not None and c.bound > best_fast:
            pruned += 1                         # Tp ≥ нижньої межі > найкращого часу
            continue
        c.fast = ev.fast(c.tree)
        best_fast = c.fast.total if best_fast is None else min(best_fast, c.fast.total)
    pool = sorted((c for c in cands if c.fast and c.fast.total <= best_fast + margin), key=lambda c: c.rank)
    refine = pool[:refine_max]
    source = cands[0]
    mh_key = fs.min_height.key
    min_h = next(c for c, (f, _) in zip(cands, fs.forms) if f.key == mh_key)
    for c in refine + [source, min_h]:
        if c.full is None:
            if c.fast is None:
                c.fast = ev.fast(c.tree)
            c.full = ev.full(c.tree)
    best = min((c for c in cands if c.full), key=lambda c: c.rank)
    return Selection(cands, best, source, min_h, pruned, len({id(c) for c in refine + [source, min_h]}))


# направлений пошук

@dataclass
class SearchStep:
    path: tuple
    move: tuple
    before: str            # запис групи до кроку
    after: str             # запис групи після кроку
    tp: int                # час після кроку (швидка оцінка)
    t1: int


@dataclass
class SearchResult:
    base: Candidate                          # форма, для якої шукались дерева
    groups: list[tuple[tuple, object]]
    starts: list[tuple[str, Candidate]]
    steps: list[SearchStep]
    start_name: str | None
    best: Candidate
    evaluations: int
    neighbours: int = 0

    @property
    def improved(self) -> bool:
        return self.best.rank[:4] < self.base.rank[:4]


def group_text(node, shapes: dict, path: tuple) -> str:
    return to_str(build_variant(node_at(node, path), shapes, path), full=True)


def start_shapes(node, system: System) -> dict[str, dict]:
    """Початкові дерева: ЛР2 та три дерева, побудовані з урахуванням параметрів системи."""
    out = {name: {} for name in START_NAMES}
    for path, g in groups(node):
        items = list(g.items)
        rules = SUM_RULES if isinstance(g, Sum) else PROD_RULES
        built = [(s, build_variant(t, {}, ())) for s, t in items]
        out["lab2"][path] = lab2_shape(built)
        out["time"][path] = canonical(greedy_shape(built, rules, system.duration))
        out["sign"][path] = canonical(sign_shape(built, rules, system.duration))
        out["chains"][path] = canonical(chains_shape(built, rules, system.duration, system.processors))
    return out


def _fast_rank(c: Candidate):
    s = c.fast
    return (s.total, s.sequential, s.exchange_time, s.compute_steps, len(c.tree_text))


def directed_search(base: Candidate, ev: Evaluator, max_evals: int = SEARCH_EVALS,
                    n_starts: int = SEARCH_STARTS, final_full: int = FINAL_FULL) -> SearchResult:
    node = base.node
    gs = groups(node)
    if base.fast is None:
        base.fast = ev.fast(base.tree)
    if not gs:
        return SearchResult(base, gs, [], [], None, base, 0)
    counter = [0]
    seen: dict[str, Candidate] = {}

    def candidate(shapes: dict, code: str) -> Candidate:
        tree = build_variant(node, shapes)
        key = ev.key(tree)
        if key not in seen:
            counter[0] += 1
            c = make_candidate(ev, base.number, code, base.origin, node, tree, shapes)
            c.fast = ev.fast(c.tree)
            seen[key] = c
        return seen[key]

    starts = [(name, candidate(shapes, base.code)) for name, shapes in start_shapes(node, ev.system).items()]
    order = sorted(starts, key=lambda x: _fast_rank(x[1]))
    distinct, chosen = set(), []
    for name, c in order:
        if c.tree_text not in distinct:
            distinct.add(c.tree_text)
            chosen.append((name, c))
    best_path, best, best_name = [], None, None
    total_neighbours = 0
    for name, cur in chosen[:n_starts]:
        path_steps = []
        while counter[0] < max_evals:
            options = []
            for gpath, _ in gs:
                for mv, shape in moves(cur.shapes[gpath]):
                    shapes = dict(cur.shapes)
                    shapes[gpath] = shape
                    options.append((gpath, mv, candidate(shapes, base.code)))
                    total_neighbours += 1
            if not options:
                break
            gpath, mv, nxt = min(options, key=lambda x: _fast_rank(x[2]))
            if _fast_rank(nxt) >= _fast_rank(cur):
                break                                    # локальний мінімум
            path_steps.append(SearchStep(gpath, mv, group_text(node, cur.shapes, gpath),
                                         group_text(node, nxt.shapes, gpath), nxt.fast.total, nxt.fast.sequential))
            cur = nxt
        if best is None or _fast_rank(cur) < _fast_rank(best):
            best, best_path, best_name = cur, path_steps, name
    # уточнення повним моделюванням: кілька найкращих дерев пошуку
    top = sorted(seen.values(), key=_fast_rank)[:final_full]
    for c in top + [best]:
        c.full = ev.full(c.tree)
    final = min(top + [best], key=lambda c: c.rank)
    if final is not best:
        best_path = best_path if final.tree_text == best.tree_text else []
        best_name = next((n for n, c in starts if c is final), best_name)
    return SearchResult(base, gs, starts, best_path, best_name, final, counter[0], total_neighbours)
