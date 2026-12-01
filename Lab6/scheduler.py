"""Програмна модель виконання дерева паралельної форми (результат ЛР2) у матричній системі.

Правила моделі:
  * система складається з P процесорних елементів (ПЕ) з локальною пам'яттю, з'єднаних
    за заданою топологією (за варіантом — «зірка» з центром ПЕ1);
  * ОКМД: за один крок усі задіяні ПЕ виконують ОДНУ Й ТУ САМУ операцію (+, -, * або /),
    тому крок триває стільки, скільки триває ця операція (+, - — 1 такт, * — 2, / — 4);
  * вхідні дані (змінні та константи) завантажуються в пам'ять потрібних ПЕ до початку обчислень;
  * проміжний результат зберігається в пам'яті ПЕ, який його обчислив. Якщо він потрібен
    іншому ПЕ, виконується крок обміну: значення пересилається по зв'язках топології
    найкоротшим маршрутом (у зірці між периферійними ПЕ — транзитом через центр);
    по кожному зв'язку за такт передається одне число в кожному напрямку;
  * кроки обчислень і обмінів чергуються, усі ПЕ синхронізовані пристроєм управління.

Планування — списковий алгоритм: на кожному кроці з готових операцій (обидва операнди вже
обчислені) обирається тип операції, до P операцій цього типу з найбільшим пріоритетом
(довжиною критичного шляху до кореня) і розподіл цих операцій по ПЕ з мінімальним часом обміну.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from lab2_bridge import Bin, Call, Index, Neg, Var, children, evaluate, label
from system import System

STRATEGIES = {
    "critical": "тип найпріоритетнішої готової операції (критичний шлях)",
    "width": "тип, якого готово найбільше операцій",
    "work": "тип з найбільшою сумою пріоритетів вибраних операцій на такт",
}
STRATEGIES_SEARCH = "перебір послідовностей типів операцій (метод гілок і меж)"
MAX_PERMUTATIONS = 5040
SEARCH_RUNS = 20000
SUBSYSTEMS = ("star", "full", "line")   # топології, що містять собі ж подібні підсистеми з меншою кількістю ПЕ


# операції дерева

@dataclass
class Task:
    id: int
    kind: str                 # інструкція: +, -, *, /, neg, ім'я функції, []
    args: tuple               # операнди: ("in", текст, вузол) — вхідне дане, ("r", id) — результат операції
    duration: int
    node: object
    level: int                # ярус операції в дереві паралельної форми
    priority: int = 0         # критичний шлях: такти від початку операції до кінця обчислення
    parent: int | None = None

    @property
    def name(self) -> str:
        return f"r{self.id}"

    @property
    def symbol(self) -> str:
        return self.kind if self.kind in ("+", "-", "*", "/") else ("n" if self.kind == "neg" else "f")

    def text(self) -> str:
        a = [arg_name(x) for x in self.args]
        if isinstance(self.node, Bin):
            return f"{self.name} = {a[0]} {self.kind} {a[1]}"
        if isinstance(self.node, Neg):
            return f"{self.name} = -{a[0]}"
        if isinstance(self.node, Index):
            return f"{self.name} = {a[0]}[{', '.join(a[1:])}]"
        return f"{self.name} = {self.kind}({', '.join(a)})"


def arg_name(arg) -> str:
    return arg[1] if arg[0] == "in" else f"r{arg[1]}"


def instruction(node) -> str:
    match node:
        case Bin(op, _, _):
            return op
        case Neg():
            return "neg"
        case Call(name, _):
            return name
        case Index():
            return "[]"
    raise TypeError(node)


def extract_tasks(tree, system: System) -> list[Task]:
    """Операції дерева. Нумерація — за ярусами, у межах ярусу — зліва направо."""
    found = []  # (вузол, ярус, порядок обходу)

    def walk(n) -> int:
        ch = children(n)
        if not ch:
            return 0
        lvl = 1 + max(walk(c) for c in ch)
        found.append((n, lvl, len(found)))
        return lvl

    walk(tree)
    order = sorted(found, key=lambda x: (x[1], x[2]))
    ids = {id(n): k for k, (n, _, _) in enumerate(order, 1)}
    tasks = []
    for k, (n, lvl, _) in enumerate(order, 1):
        args = tuple(("r", ids[id(c)]) if children(c) else ("in", label(c), c) for c in children(n))
        kind = instruction(n)
        tasks.append(Task(k, kind, args, system.duration(kind), n, lvl))
    by_id = {t.id: t for t in tasks}
    for t in tasks:
        for a in t.args:
            if a[0] == "r":
                by_id[a[1]].parent = t.id
    for t in reversed(tasks):  # батьки мають більші номери, тому їх пріоритет уже відомий
        t.priority = t.duration + (by_id[t.parent].priority if t.parent else 0)
    return tasks


# розклад

@dataclass
class Hop:
    value: str        # ім'я результату, що пересилається
    src: int          # з якого ПЕ
    dst: int          # до якого ПЕ (сусіднього)
    tact: int         # номер такту обміну всередині кроку (1, 2, …)


@dataclass
class Step:
    kind: str                         # "compute" або "exchange"
    start: int                        # перший такт кроку (такти нумеруються з 1)
    duration: int
    op: str = ""
    work: dict = field(default_factory=dict)      # ПЕ -> Task
    hops: list = field(default_factory=list)      # для обміну
    tacts: int = 0                                # для обміну: кількість тактів передачі

    @property
    def end(self) -> int:
        return self.start + self.duration - 1


@dataclass
class Schedule:
    system: System
    tasks: list[Task]
    steps: list[Step]
    strategy: str
    inputs: dict          # ПЕ -> список вхідних даних, які треба завантажити заздалегідь
    result_pe: int | None
    value: float | None = None
    search_runs: int = 0
    exhaustive: bool | None = None
    used: int | None = None           # якщо задіяно лише перші q ПЕ (решта замасковані)

    @property
    def total(self) -> int:                 # Tp
        return sum(s.duration for s in self.steps)

    @property
    def sequential(self) -> int:            # T1 — послідовне виконання на одному ПЕ
        return sum(t.duration for t in self.tasks)

    @property
    def compute_time(self) -> int:
        return sum(s.duration for s in self.steps if s.kind == "compute")

    @property
    def exchange_time(self) -> int:
        return sum(s.duration for s in self.steps if s.kind == "exchange")

    @property
    def critical_path(self) -> int:
        return max((t.priority for t in self.tasks), default=0)

    @property
    def speedup(self) -> float:
        return self.sequential / self.total if self.total else 1.0

    @property
    def efficiency(self) -> float:
        return self.speedup / self.system.processors

    @property
    def transfers(self) -> int:
        return sum(len(s.hops) for s in self.steps)

    def busy(self, pe: int) -> int:
        return sum(s.duration for s in self.steps if s.kind == "compute" and pe in s.work)

    @property
    def compute_steps(self) -> int:
        return sum(1 for s in self.steps if s.kind == "compute")


# обмін

def plan_exchange(system: System, needs: dict, loc: dict, priority: dict) -> list[Hop]:
    """needs: ім'я значення -> множина ПЕ-адресатів. Моделюємо обмін по тактах: на кожному такті
    кожен зв'язок передає одне число в кожному напрямку; транзитний ПЕ пересилає далі значення,
    отримане на попередньому такті."""
    pending = []  # [значення, u, v, кількість наступних переходів маршруту]
    for value, dests in needs.items():
        hops = {}
        for d in sorted(dests):
            src = min(loc[value], key=lambda s: (system.distance(s, d), system.hub_order.index(s)))
            path = system.paths[src, d]
            for i in range(len(path) - 1):
                key = (path[i], path[i + 1])
                hops[key] = max(hops.get(key, 0), len(path) - 2 - i)
        pending += [[value, u, v, rest] for (u, v), rest in hops.items()]
    have = {v: set(loc[v]) for v in needs}
    out, tact = [], 0
    while pending:
        tact += 1
        used, done = set(), []
        for item in sorted(pending, key=lambda x: (-x[3], -priority.get(x[0], 0), x[0], x[1], x[2])):
            value, u, v, _ = item
            if u in have[value] and (u, v) not in used:
                used.add((u, v))
                done.append(item)
        if not done:
            raise RuntimeError("обмін неможливий: немає маршруту")
        for item in done:
            pending.remove(item)
            have[item[0]].add(item[2])
            out.append(Hop(item[0], item[1], item[2], tact))
    return out


# планування

class Simulator:
    """Один прогін спискового алгоритму. prefix — номери типів операцій (серед відсортованих
    готових типів), які треба обрати на перших кроках; далі працює стратегія strategy.
    bound — прогін переривається, щойно час досягає цієї межі (метод гілок і меж)."""

    def __init__(self, tree, system: System, strategy: str = "critical", prefix: tuple = (),
                 bound: int | None = None):
        self.system = system
        self.strategy = strategy
        self.tasks = extract_tasks(tree, system)
        self.by_id = {t.id: t for t in self.tasks}
        self.prefix = prefix
        self.bound = bound
        self.trace: list[tuple[int, int]] = []    # (кількість готових типів, обраний номер) на кожному кроці
        self.aborted_at: int | None = None        # номер кроку, на якому прогін перервано

    def run(self) -> Schedule | None:
        sysm, p = self.system, self.system.processors
        done: set[int] = set()
        loc: dict[str, set[int]] = {}           # результат -> ПЕ, у пам'яті яких він є
        inputs: dict[int, list[str]] = {k: [] for k in range(p)}
        steps: list[Step] = []
        time = 1
        prio = {t.name: t.priority for t in self.tasks}
        while len(done) < len(self.tasks):
            if self.bound is not None and time - 1 + self.remaining_bound(done) >= self.bound:
                self.aborted_at = len(self.trace)
                return None
            ready = [t for t in self.tasks if t.id not in done
                     and all(a[0] == "in" or a[1] in done for a in t.args)]
            batch = self.choose(ready)
            mapping, hops = self.assign(batch, loc, prio)
            if hops:  # крок обміну (при нульовому часі пересилання він не займає тактів)
                tacts = max(h.tact for h in hops)
                st = Step("exchange", time, tacts * sysm.transfer_time, hops=hops, tacts=tacts)
                for h in hops:
                    loc[h.value].add(h.dst)
                steps.append(st)
                time += st.duration
            dur = batch[0].duration
            st = Step("compute", time, dur, op=batch[0].kind)
            for t in batch:
                pe = mapping[t.id]
                st.work[pe] = t
                loc[t.name] = {pe}
                done.add(t.id)
                for a in t.args:
                    if a[0] == "in" and a[1] not in inputs[pe]:
                        inputs[pe].append(a[1])
            steps.append(st)
            time += dur
        if self.bound is not None and time - 1 >= self.bound:
            self.aborted_at = len(self.trace)
            return None
        root = self.tasks[-1] if self.tasks else None
        result_pe = next(iter(loc[root.name])) if root else None
        return Schedule(sysm, self.tasks, steps, self.strategy, inputs, result_pe)

    def remaining_bound(self, done: set[int]) -> int:
        """Нижня межа часу, що залишився: найдовший критичний шлях серед невиконаних операцій
        та ОКМД-межа (операції одного типу — не більше P за крок, кроки різних типів не суміщаються)."""
        counts: dict[str, int] = {}
        cp = 0
        for t in self.tasks:
            if t.id not in done:
                counts[t.kind] = counts.get(t.kind, 0) + 1
                cp = max(cp, t.priority)
        p = self.system.processors
        return max(cp, sum(-(-n // p) * self.system.duration(k) for k, n in counts.items()))

    # ---------------------------------------------- вибір операцій для кроку
    def choose(self, ready: list[Task]) -> list[Task]:
        p = self.system.processors
        groups: dict[str, list[Task]] = {}
        for t in sorted(ready, key=lambda t: (-t.priority, t.id)):
            groups.setdefault(t.kind, []).append(t)

        def key(kind):
            g = groups[kind]
            top = g[:p]
            cp, width = g[0].priority, len(top)
            if self.strategy == "width":
                return (-width, -cp, g[0].duration, kind)
            if self.strategy == "work":
                return (-sum(t.priority for t in top) / g[0].duration, -cp, kind)
            return (-cp, -width, g[0].duration, kind)      # critical (і продовження при переборі)

        kinds = sorted(groups)
        step = len(self.trace)
        if step < len(self.prefix):
            k = self.prefix[step]
        else:
            k = kinds.index(min(groups, key=key))
        self.trace.append((len(kinds), k))
        return groups[kinds[k]][:p]

    # ---------------------------------------------- розподіл операцій по ПЕ
    def assign(self, batch: list[Task], loc: dict, prio: dict):
        sysm = self.system
        pes = range(sysm.processors)
        if sysm.processors <= 7:
            candidates = itertools.permutations(pes, len(batch))
        else:  # для великої кількості ПЕ — лише кілька варіантів (зсуви порядку)
            candidates = [tuple((k + s) % sysm.processors for k in range(len(batch)))
                          for s in range(sysm.processors)]
        best = None
        for perm in itertools.islice(candidates, MAX_PERMUTATIONS):
            mapping = {t.id: pe for t, pe in zip(batch, perm)}
            needs: dict[str, set[int]] = {}
            for t in batch:
                for a in t.args:
                    if a[0] == "r":
                        name = f"r{a[1]}"
                        if mapping[t.id] not in loc[name]:
                            needs.setdefault(name, set()).add(mapping[t.id])
            hops = plan_exchange(sysm, needs, loc, prio) if needs else []
            tacts = max((h.tact for h in hops), default=0)
            key = (tacts, self.future_cost(batch, mapping, loc), len(hops),
                   sum(t.priority * sysm.hub_order.index(mapping[t.id]) for t in batch), perm)
            if best is None or key < best[0]:
                best = (key, mapping, hops)
        return best[1], best[2]

    def future_cost(self, batch: list[Task], mapping: dict, loc: dict) -> int:
        """Оцінка майбутнього обміну. Для кожної батьківської операції беруться ПЕ, де вже є
        (або на цьому кроці обчислюються) її операнди, і знаходиться найменша кількість тактів,
        за яку всі ці операнди можна зібрати в одному ПЕ: min по z max по i відстань(ПЕ_i, z)."""
        sysm = self.system
        cost = 0
        for parent in {t.parent for t in batch if t.parent is not None}:
            places = []
            for a in self.by_id[parent].args:
                if a[0] != "r":
                    continue
                if a[1] in mapping:
                    places.append({mapping[a[1]]})
                elif f"r{a[1]}" in loc:
                    places.append(loc[f"r{a[1]}"])
            if len(places) > 1:
                cost += min(max(min(sysm.distance(s, z) for s in pl) for pl in places)
                            for z in range(sysm.processors))
        return cost


def simulate(tree, system: System, strategy: str | None = None, search: bool = True,
             max_runs: int = SEARCH_RUNS) -> Schedule:
    """Моделювання на системі system. Пристрій управління матричної системи може маскувати ПЕ,
    тому, крім усіх P процесорів, розглядаються й підсистеми з q < P ПЕ тієї самої топології
    (для зірки — центр і q-1 периферійних ПЕ), і обирається найкоротший розклад. Так більша
    кількість ПЕ ніколи не погіршує результат."""
    best = _simulate_fixed(tree, system, strategy, search, max_runs)
    if strategy or system.topology not in SUBSYSTEMS:
        return best
    for q in range(1, system.processors):
        sub = System(q, system.topology, system.transfer_time, dict(system.op_time))
        sch = _simulate_fixed(tree, sub, None, search, max_runs)
        if sch.total < best.total:
            sch.system = system
            sch.inputs = {k: sch.inputs.get(k, []) for k in range(system.processors)}
            sch.used = q
            best = sch
    return best


def _simulate_fixed(tree, system: System, strategy: str | None, search: bool, max_runs: int) -> Schedule:
    """Без явної стратегії пробуються всі три стратегії, а потім (search=True) перебираються
    послідовності типів операцій методом гілок і меж: на кожному кроці можна обрати будь-який
    із готових типів, гілка відкидається, щойно її нижня межа досягає найкращого часу."""
    names = [strategy] if strategy else list(STRATEGIES)
    best = None
    for name in names:
        sch = Simulator(tree, system, name).run()
        if best is None or sch.total < best.total:
            best = sch
    best.search_runs, best.exhaustive = 0, None
    if strategy or not search or not best.tasks or system.processors == 1:
        return best
    runs, stack, exhaustive = 0, [()], True
    while stack:
        if runs >= max_runs:
            exhaustive = False
            break
        prefix = stack.pop()
        sim = Simulator(tree, system, "search", prefix, bound=best.total)
        sch = sim.run()
        runs += 1
        if sch is not None:
            best = sch
        # Кожна послідовність перебирається рівно один раз: від прогону відгалужуються варіанти,
        # що відрізняються від нього вперше на кроці j > префікса. Кроки, до яких прогін не дійшов
        # (час уже досяг найкращого), не розгалужуються — це і є відсікання гілок.
        chosen = tuple(k for _, k in sim.trace)
        for j in range(len(sim.trace) - 1, len(prefix) - 1, -1):
            n, k0 = sim.trace[j]
            stack += [chosen[:j] + (k,) for k in range(n - 1, -1, -1) if k != k0]
    best.search_runs, best.exhaustive = runs, exhaustive
    return best


# перевірка розкладу

class ScheduleError(Exception):
    pass


def replay(schedule: Schedule, env: dict) -> float:
    """Повторно «виконує» розклад на моделі пам'яті ПЕ і повертає значення виразу.
    Перевіряє правила моделі: одна операція на крок, кожен ПЕ — не більше однієї операції,
    операнди мають бути в локальній пам'яті ПЕ, пересилання — лише між сусідами, по зв'язку
    не більше одного числа в кожному напрямку за такт."""
    sysm = schedule.system
    mem = {k: {} for k in range(sysm.processors)}
    leaves = {a[1]: a[2] for t in schedule.tasks for a in t.args if a[0] == "in"}
    for pe, names in schedule.inputs.items():
        for n in names:
            mem[pe][n] = float(evaluate(leaves[n], env))
    links = {frozenset(l) for l in sysm.links}
    executed = set()
    time = 1
    for st in schedule.steps:
        if st.start != time:
            raise ScheduleError(f"крок починається з такту {st.start}, очікувався {time}")
        time += st.duration
        if st.kind == "exchange":
            by_tact: dict[int, list[Hop]] = {}
            for h in st.hops:
                by_tact.setdefault(h.tact, []).append(h)
            for tact in sorted(by_tact):
                used, arrived = set(), []
                for h in by_tact[tact]:
                    if frozenset((h.src, h.dst)) not in links:
                        raise ScheduleError(f"немає зв'язку {h.src + 1}-{h.dst + 1}")
                    if (h.src, h.dst) in used:
                        raise ScheduleError("зв'язок зайнятий")
                    used.add((h.src, h.dst))
                    if h.value not in mem[h.src]:
                        raise ScheduleError(f"{h.value} відсутнє в ПЕ{h.src + 1}")
                    arrived.append((h.dst, h.value, mem[h.src][h.value]))
                for dst, name, val in arrived:
                    mem[dst][name] = val
            if st.duration != st.tacts * sysm.transfer_time:
                raise ScheduleError("тривалість обміну")
            continue
        kinds = {t.kind for t in st.work.values()}
        if len(kinds) != 1 or len(st.work) > sysm.processors:
            raise ScheduleError("порушено принцип ОКМД")
        if st.duration != sysm.duration(kinds.pop()):
            raise ScheduleError("тривалість операції")
        results = []
        for pe, t in st.work.items():
            vals = []
            for a in t.args:
                name = arg_name(a)
                if name not in mem[pe]:
                    raise ScheduleError(f"{name} відсутнє в пам'яті ПЕ{pe + 1} для {t.text()}")
                vals.append(mem[pe][name])
            if t.id in executed:
                raise ScheduleError(f"{t.name} обчислено двічі")
            executed.add(t.id)
            results.append((pe, t.name, apply(t, vals)))
        for pe, name, val in results:
            mem[pe][name] = val
    if len(executed) != len(schedule.tasks):
        raise ScheduleError("виконано не всі операції")
    if not schedule.tasks:
        return None
    root = schedule.tasks[-1].name
    return mem[schedule.result_pe][root]


def apply(task: Task, vals: list[float]) -> float:
    """Виконання однієї операції ПЕ (через обчислювач ЛР2, щоб функції збігалися)."""
    names = [f"_{k}" for k in range(len(vals))]
    env = dict(zip(names, vals))
    args = [Var(n) for n in names]
    match task.node:
        case Bin(op, _, _):
            node = Bin(op, args[0], args[1])
        case Neg():
            node = Neg(args[0])
        case Call(name, _):
            node = Call(name, tuple(args))
        case Index():
            node = Index(args[0], tuple(args[1:]))
        case _:
            raise TypeError(task.node)
    return evaluate(node, env)
