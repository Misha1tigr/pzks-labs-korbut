"""ЛР5: моделювання виконання арифметичного виразу в матричній паралельній системі.

Вхідні дані — дерево паралельної форми, побудоване програмою ЛР2. Варіант 14:
матрична система, P = 3 процесорні елементи, топологія «зірка»;
час операцій: + та - — 1 такт, * — 2 такти, / — 4 такти.
"""
import argparse
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

from gantt import save_gantt, save_topology, steps_listing, text_gantt, utilisation
from lab2_bridge import (ParseError, ascii_tree, build, check_syntax, equivalent, evaluate, normalize, parse,
                         save_image, simplify, stats, to_str, variables)
from scheduler import STRATEGIES, Schedule, ScheduleError, replay, simulate
from system import TOPOLOGIES, System

TESTS = [
    ("Т1", "a+b+c+d+e+f+g+h", "Сума восьми змінних (тест М1 з ЛР2)"),
    ("Т2", "a/b/c/d/e/f/g/h", "Ланцюжок ділень (тест М3 з ЛР2)"),
    ("Т3", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j", "Різні пріоритети операцій (тест М4 з ЛР2)"),
    ("Т4", "a+b*c + k - x - d - e - f/g/h/q", "Приклад з пам'ятки ЛР2"),
    ("Т5", "(a+b)*(c-d) + (e-f)*(g+h)/(k+m)", "Додавання та віднімання на одному ярусі"),
    ("Т6", "a-b*(k-t+(f-g)*(f*5.9-q)+(w-y*(m-1))/p)-(x-3)*(x+3)/(d+q-w)", "Вкладені дужки (тест Д5 з ЛР4)"),
]
FILE_NAMES = {"Т": "T"}
VARIANT = System(processors=3, topology="star", transfer_time=1)
CHECK_TRIALS = 5


def file_name(name: str) -> str:
    return "".join(FILE_NAMES.get(ch, ch) for ch in name)


@dataclass
class Result:
    expr: str
    syntax_report: str | None = None
    parse_error: str | None = None
    math_errors: list = field(default_factory=list)
    source: object = None
    tree: object = None
    schedule: Schedule | None = None
    tree_equivalent: bool | None = None
    model_correct: bool | None = None
    model_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.schedule is not None


def process(expr: str, system: System = VARIANT, strategy: str | None = None) -> Result:
    res = Result(expr)
    res.syntax_report = check_syntax(expr)
    if res.syntax_report:
        return res
    try:
        res.source = parse(expr)
    except ParseError as e:
        res.parse_error = str(e)
        return res
    normalized = normalize(res.source)
    _, res.math_errors = simplify(normalized)
    if res.math_errors:
        return res
    res.tree = build(normalized)                       # дерево паралельної форми (ЛР2)
    names = variables(res.source)
    res.tree_equivalent = equivalent(res.source, res.tree, names)
    res.schedule = simulate(res.tree, system, strategy)
    res.model_correct, res.model_error = check_model(res.source, res.schedule, names)
    return res


def check_model(source, sch: Schedule, names: set[str]) -> tuple[bool | None, str | None]:
    """Повторно виконує розклад на моделі пам'яті ПЕ та порівнює результат зі значенням виразу."""
    if not sch.tasks:
        return None, None
    rng = random.Random(2026)
    checked = 0
    for _ in range(CHECK_TRIALS * 4):
        env = {v: rng.uniform(0.5, 3.0) for v in sorted(names)}
        try:
            expected = float(evaluate(source, env))
            got = replay(sch, env)
        except ScheduleError as e:
            return False, str(e)
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        if not math.isclose(expected, got, rel_tol=1e-9, abs_tol=1e-9):
            return False, f"отримано {got}, очікувалось {expected}"
        sch.value = got
        checked += 1
        if checked == CHECK_TRIALS:
            break
    return (True, None) if checked else (None, None)


# вивід

def check_text(flag) -> str:
    return {True: "так", False: "НІ", None: "не вдалося перевірити"}[flag]


def simd_bound(sch: Schedule) -> int:
    """Нижня межа часу обчислень в ОКМД-системі: операції одного типу виконуються не більше
    ніж по P за крок, а кроки різних типів не суміщаються."""
    counts: dict[str, int] = {}
    for t in sch.tasks:
        counts[t.kind] = counts.get(t.kind, 0) + 1
    p = sch.system.processors
    return sum(math.ceil(n / p) * sch.system.duration(k) for k, n in counts.items())


def ops_summary(sch: Schedule) -> str:
    counts: dict[str, int] = {}
    for t in sch.tasks:
        counts[t.kind] = counts.get(t.kind, 0) + 1
    return ", ".join(f"«{k}» — {n}" for k, n in counts.items())


def strategy_text(sch: Schedule) -> str:
    if sch.strategy == "search":
        how = "усі варіанти" if sch.exhaustive else "обмежений перебір"
        return f"знайдено перебором послідовностей типів операцій, прогонів: {sch.search_runs}, {how}"
    tail = f"; перебір послідовностей типів операцій (прогонів: {sch.search_runs}) кращого не знайшов"         if sch.search_runs else ""
    return f"вибір типу операції: {STRATEGIES[sch.strategy]}{tail}"


def describe_system(system: System) -> list[str]:
    times = ", ".join(f"{op} — {t} т." for op, t in system.op_time.items())
    return [
        f"Система: матрична (ОКМД), P = {system.processors}, топологія «{TOPOLOGIES[system.topology]}»; "
        f"зв'язки: {system.describe_links()}",
        f"Час операцій: {times}; пересилання числа по зв'язку — {system.transfer_time} т.",
    ]


def format_result(res: Result, verbose: bool = True) -> str:
    out = [f"Вхідний вираз: {res.expr}"]
    if res.syntax_report:
        out += ["Вираз містить помилки (перевірка ЛР1), моделювання не виконується:", res.syntax_report]
        return "\n".join(out)
    if res.parse_error:
        out.append(f"Помилка: {res.parse_error}")
        return "\n".join(out)
    out.append("Синтаксична перевірка (ЛР1): помилок не знайдено")
    if res.math_errors:
        out.append(f"Знайдено недопустимих операцій: {len(res.math_errors)}")
        out += [f"  {k}. {e}" for k, e in enumerate(res.math_errors, 1)]
        out.append("Моделювання не виконується: виправте вказані терми.")
        return "\n".join(out)
    sch = res.schedule
    st = stats(res.tree)
    out.append(f"Дерево паралельної форми (ЛР2): {to_str(res.tree, full=True)}")
    out.append(f"Висота дерева: {st.height}; операцій: {st.operations} ({ops_summary(sch)}); "
               f"еквівалентність вихідному виразу: {check_text(res.tree_equivalent)}")
    if not sch.tasks:
        out.append("Вираз не містить операцій — моделювати нічого.")
        return "\n".join(out)
    if verbose:
        out.append("Дерево:")
        out.append(ascii_tree(res.tree))
        out.append("Операції дерева (ярус, тривалість, пріоритет — довжина критичного шляху до кінця):")
        w = max(len(t.text()) for t in sch.tasks)
        for t in sch.tasks:
            out.append(f"  {t.text():<{w}}   ярус {t.level}, {t.duration} т., пріоритет {t.priority}")
    out += describe_system(sch.system)
    inputs = "; ".join(f"{sch.system.pe_name(pe)}: {', '.join(v) if v else '—'}" for pe, v in sch.inputs.items())
    out.append(f"Початкове розміщення вхідних даних: {inputs}")
    out.append(f"Розклад ({strategy_text(sch)}):")
    if sch.used:
        out.append(f"  (найкоротший розклад задіює лише ПЕ1–ПЕ{sch.used}, решта ПЕ замасковані)")
    out.append(steps_listing(sch))
    if verbose:
        out.append("Діаграма Ганта (символ — операція ПЕ, ':' — крок обміну, '.' — простій; "
                   "'>' / '<' — пересилання по зв'язку):")
        out.append(text_gantt(sch))
    root = sch.tasks[-1]
    out.append(f"Результат {root.name} знаходиться в пам'яті {sch.system.pe_name(sch.result_pe)}")
    out.append(f"Час послідовного виконання (1 ПЕ): T1 = {sch.sequential} т.")
    out.append(f"Час виконання в системі: Tp = {sch.total} т. (обчислення — {sch.compute_time} т., кроків "
               f"обчислень — {sch.compute_steps}, обміни — {sch.exchange_time} т., пересилань — {sch.transfers})")
    out.append(f"Нижня межа: Tp ≥ {max(sch.critical_path, simd_bound(sch))} т. (критичний шлях — "
               f"{sch.critical_path} т., ОКМД-межа — {simd_bound(sch)} т.)")
    out.append(f"Коефіцієнт прискорення: Ky = T1/Tp = {sch.sequential}/{sch.total} = {sch.speedup:.3f}")
    out.append(f"Ефективність: E = Ky/P = {sch.speedup:.3f}/{sch.system.processors} = {sch.efficiency:.3f}")
    out.append(f"Завантаження ПЕ: {utilisation(sch)}")
    msg = check_text(res.model_correct)
    if res.model_error:
        msg += f" ({res.model_error})"
    out.append(f"Перевірка моделі (значення в пам'яті ПЕ = значення виразу, {CHECK_TRIALS} наборів): {msg}")
    return "\n".join(out)


# дослідження

def metrics(tree, system: System) -> Schedule:
    return simulate(tree, system)


def comparison_rows(results: list[tuple[str, Result]]) -> list[list[str]]:
    """Для кожного виразу: варіант (зірка, τ = 1), без витрат на обмін (τ = 0), повнозв'язна система."""
    rows = []
    for name, res in results:
        if not res.ok or not res.schedule.tasks:
            continue
        s = res.schedule
        ideal = metrics(res.tree, System(VARIANT.processors, VARIANT.topology, 0))
        full = metrics(res.tree, System(VARIANT.processors, "full", VARIANT.transfer_time))
        rows.append([name, str(s.sequential), str(max(s.critical_path, simd_bound(s))), str(s.total),
                     str(s.exchange_time), f"{s.speedup:.2f}", f"{s.efficiency:.2f}", str(ideal.total),
                     str(full.total)])
    return rows


def comparison_table(results) -> str:
    head = ["тест", "T1", "межа", "Tp", "обмін", "Ky", "E", "Tp(τ=0)", "Tp(повн.)"]
    rows = comparison_rows(results)
    widths = [max(len(head[k]), *(len(r[k]) for r in rows)) for k in range(len(head))]
    line = lambda r: "  " + " | ".join(c.rjust(w) for c, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(head), "  " + "-+-".join("-" * w for w in widths)] + [line(r) for r in rows])


def processors_rows(tree, counts=range(1, 6)) -> list[list[str]]:
    rows = []
    for p in counts:
        s = metrics(tree, System(p, VARIANT.topology, VARIANT.transfer_time))
        rows.append([str(p), str(s.total), str(s.compute_time), str(s.exchange_time), f"{s.speedup:.2f}",
                     f"{s.efficiency:.2f}"])
    return rows


def processors_table(tree) -> str:
    head = ["P", "Tp", "обчисл.", "обмін", "Ky", "E"]
    rows = processors_rows(tree)
    widths = [max(len(head[k]), *(len(r[k]) for r in rows)) for k in range(len(head))]
    line = lambda r: "  " + " | ".join(c.rjust(w) for c, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(head), "  " + "-+-".join("-" * w for w in widths)] + [line(r) for r in rows])


# запуск

def save_images(res: Result, directory: Path, name: str):
    directory.mkdir(parents=True, exist_ok=True)
    if res.ok and res.schedule.tasks:
        save_image(res.tree, str(directory / f"{name}_tree.png"))
        save_gantt(res.schedule, str(directory / f"{name}_gantt.png"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Моделювання виконання арифметичного виразу в матричній системі")
    ap.add_argument("expr", nargs="*", help="вирази для моделювання")
    ap.add_argument("--demo", action="store_true", help="прогнати всі тести та дослідження")
    ap.add_argument("-p", "--processors", type=int, default=VARIANT.processors, help="кількість ПЕ (3)")
    ap.add_argument("-t", "--topology", choices=list(TOPOLOGIES), default=VARIANT.topology, help="топологія")
    ap.add_argument("--transfer", type=int, default=VARIANT.transfer_time, help="тактів на одне пересилання")
    ap.add_argument("--strategy", choices=list(STRATEGIES), help="стратегія вибору типу операції")
    ap.add_argument("--images", metavar="DIR", help="зберегти рисунки дерев і діаграм Ганта в каталог")
    ap.add_argument("--brief", action="store_true", help="без дерева та діаграми Ганта")
    args = ap.parse_args()
    system = System(args.processors, args.topology, args.transfer)

    if args.demo:
        cases = TESTS
    elif args.expr:
        cases = [(f"expr{k}", e, "") for k, e in enumerate(args.expr, 1)]
    else:
        while expr := input("Вираз (порожній рядок — вихід): "):
            print(format_result(process(expr, system, args.strategy), not args.brief), end="\n\n")
        return
    if args.images:
        Path(args.images).mkdir(parents=True, exist_ok=True)
        save_topology(system, str(Path(args.images) / "topology.png"))
    results = []
    for name, expr, comment in cases:
        if args.demo:
            print(f"===== Тест {name}. {comment} =====")
        res = process(expr, system, args.strategy)
        results.append((name, res))
        print(format_result(res, not args.brief), end="\n\n")
        if args.images:
            save_images(res, Path(args.images), file_name(name))
    if args.demo and system == VARIANT:
        print("===== Зведена таблиця (P = 3, зірка) =====")
        print("T1 — послідовне виконання, межа — нижня межа Tp, обмін — такти обмінів; Tp(τ=0) — та сама система")
        print("без витрат часу на пересилання, Tp(повн.) — повнозв'язна система з 3 ПЕ (кожен ПЕ з'єднаний з кожним)")
        print(comparison_table(results), end="\n\n")
        big = next(r for n, r in results if n == "Т6")
        print("===== Залежність від кількості процесорів (тест Т6, топологія «зірка») =====")
        print(processors_table(big.tree))


if __name__ == "__main__":
    main()
