"""ЛР6: вибір оптимального способу розпаралелювання арифметичного виразу для заданої паралельної
системи з урахуванням її параметрів.

Вхідні дані — множина дерев паралельної форми, отримана програмами ЛР2–ЛР4 (вихідна форма, форми
з винесенням за дужки та з розкриттям дужок). Усі дерева моделюються на системі ЛР5; варіант 14:
матрична система, P = 3, топологія «зірка»; + та - — 1 такт, * — 2 такти, / — 4 такти.
Крім вибору з готової множини, програма виконує направлений пошук дерев, адекватних архітектурі:
перегрупування елементів сум і добутків за комутативним та асоціативним законами.
"""
import argparse
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

from forms import BEAM, LIMIT, MAX_DEPTH
from gantt import save_gantt, save_topology, steps_listing, text_gantt, utilisation
from lab2_bridge import (ParseError, ascii_tree, check_syntax, equivalent, evaluate, normalize, parse, save_image,
                         simplify, to_str, variables)
from optimizer import (START_NAMES, Candidate, Evaluator, FormSet, SearchResult, Selection, directed_search,
                       form_set, select)
from scheduler import Schedule, ScheduleError, replay
from system import TOPOLOGIES, System
from variants import count_shapes

TESTS = [
    ("О1", "a+b+c+d+e+f+g+h", "Сума восьми змінних (тест М1 з ЛР2, Т1 з ЛР5)"),
    ("О2", "a/b/c/d/e/f/g/h", "Ланцюжок ділень (тест М3 з ЛР2, Т2 з ЛР5)"),
    ("О3", "a*(b+c-1)*d", "Дужка між двома множниками (тест Д1 з ЛР4)"),
    ("О4", "(a-c)*k+(b-c)*t-(a-t)*x", "Приклад з пам'ятки ЛР3–4 (тест П1 з ЛР4)"),
    ("О5", "(a+b)*(c-d) + (e-f)*(g+h)/(k+m)", "Добутки дужок (тест Т5 з ЛР5)"),
    ("О6", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j", "Різні пріоритети операцій (тест М4 з ЛР2, Т3 з ЛР5)"),
    ("О7", "a-b*(k-t)-(f-g)*(f*5.9-q)-(f+g)/(d+q-w)", "Кілька дужок у сумі (тест Д4 з ЛР4)"),
    ("О8", "a-b*(k-t+(f-g)*(f*5.9-q)+(w-y*(m-1))/p)-(x-3)*(x+3)/(d+q-w)", "Вкладені дужки (тест Д5 з ЛР4, Т6 з ЛР5)"),
]
FILE_NAMES = {"О": "O"}
VARIANT = System(processors=3, topology="star", transfer_time=1)
SEARCH_FORMS = 3        # направлений пошук запускається для 3 найкращих форм множини (і для вихідної форми)
TABLE_ROWS = 10
CHECK_TRIALS = 5


def file_name(name: str) -> str:
    return "".join(FILE_NAMES.get(ch, ch) for ch in name)


@dataclass
class Result:
    expr: str
    system: System = VARIANT
    syntax_report: str | None = None
    parse_error: str | None = None
    math_errors: list = field(default_factory=list)
    source: object = None
    normalized: object = None
    forms: FormSet | None = None
    selection: Selection | None = None
    searches: list[SearchResult] = field(default_factory=list)
    best: Candidate | None = None                 # оптимальне дерево (множина + направлений пошук)
    evaluator: Evaluator | None = None
    equivalent: bool | None = None
    model_correct: bool | None = None
    model_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.selection is not None

    @property
    def search_best(self) -> Candidate | None:
        found = [s.best for s in self.searches]
        return min(found, key=lambda c: c.rank) if found else None


def process(expr: str, system: System = VARIANT, search: bool = True, limit: int = LIMIT,
            beam: int = BEAM) -> Result:
    res = Result(expr, system)
    res.syntax_report = check_syntax(expr)
    if res.syntax_report:
        return res
    try:
        res.source = parse(expr)
    except ParseError as e:
        res.parse_error = str(e)
        return res
    res.normalized = normalize(res.source)
    _, res.math_errors = simplify(res.normalized)
    if res.math_errors:
        return res
    res.evaluator = ev = Evaluator(system)
    res.forms = form_set(res.normalized, limit, beam)       # множина форм ЛР2–ЛР4
    res.selection = sel = select(res.forms, ev)               # вибір з множини
    res.best = sel.best
    if search and sel.best.schedule.tasks:
        bases = []
        for c in sel.ranked():
            if c.full and c.tree_text not in {b.tree_text for b in bases}:
                bases.append(c)
            if len(bases) == SEARCH_FORMS:
                break
        if sel.source not in bases:
            bases.append(sel.source)
        res.searches = [directed_search(b, ev) for b in bases]
        res.best = min([sel.best] + [s.best for s in res.searches], key=lambda c: c.rank)
    names = variables(res.source)
    res.equivalent = equivalent(res.source, res.best.tree, names)
    res.model_correct, res.model_error = check_model(res.source, res.best.schedule, names)
    return res


def check_model(source, sch: Schedule, names: set[str]) -> tuple[bool | None, str | None]:
    """Повторно виконує розклад на моделі пам'яті ПЕ (ЛР5) і порівнює результат зі значенням виразу."""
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
        checked += 1
        if checked == CHECK_TRIALS:
            break
    return (True, None) if checked else (None, None)


# вивід

def check_text(flag) -> str:
    return {True: "так", False: "НІ", None: "не вдалося перевірити"}[flag]


def describe_system(system: System) -> str:
    times = ", ".join(f"{op} — {t} т." for op, t in system.op_time.items())
    return (f"Система: матрична (ОКМД), P = {system.processors}, топологія «{TOPOLOGIES[system.topology]}» "
            f"({system.describe_links()}); час операцій: {times}; пересилання — {system.transfer_time} т.")


def search_mode(fs: FormSet) -> str:
    if fs.exhaustive:
        return "повний перебір"
    return f"обмежений перебір: після {LIMIT} форм — {BEAM} найкращих на крок, не більше {MAX_DEPTH} кроків"


def metrics(c: Candidate) -> str:
    s = c.schedule
    return (f"T1 = {s.sequential}, Tp = {s.total} (обчислення {s.compute_time}, обміни {s.exchange_time}), "
            f"Ky = {s.speedup:.2f}, E = {s.efficiency:.2f}")


def forms_table(rows: list[Candidate], numbered: bool = True) -> str:
    head = ["№", "код", "звідки", "h", "T1", "межа", "Tp", "обмін", "Ky", "E", "форма"]
    body = []
    for c in rows:
        s = c.schedule
        tp = f"{s.total}" + ("" if c.full else "*")
        body.append([str(c.number), c.code, c.origin, str(c.height), str(c.t1), str(c.bound), tp,
                     str(s.exchange_time), f"{s.speedup:.2f}", f"{s.efficiency:.2f}", c.text])
    widths = [max(len(head[k]), *(len(r[k]) for r in body)) for k in range(len(head) - 1)]
    line = lambda r: "  " + " | ".join(c.rjust(w) for c, w in zip(r, widths)) + " | " + r[-1]  # noqa: E731
    return "\n".join([line(head)] + [line(r) for r in body])


def describe_move(step) -> str:
    kind = "обмін місцями" if step.move[0] == "swap" else "перегрупування"
    return kind


def format_search(sr: SearchResult) -> list[str]:
    b = sr.base
    out = [f"  Форма №{b.number} ({b.code}), дерево ЛР2: Tp = {b.schedule.total}"]
    if not sr.groups:
        out.append("    сум і добутків з трьох і більше елементів немає — інших дерев форма не має")
        return out
    sizes = ", ".join(str(len(g.items)) for _, g in sr.groups)
    variety = 1
    for _, g in sr.groups:
        variety *= count_shapes(len(g.items))
    out.append(f"    груп для перегрупування: {len(sr.groups)} (елементів: {sizes}); усього різних дерев: {variety}")
    out.append("    початкові дерева: " + "; ".join(f"{START_NAMES[n]} — {c.fast.total} т." for n, c in sr.starts))
    if sr.steps:
        out.append(f"    спуск від дерева «{START_NAMES[sr.start_name]}»:")
        for k, st in enumerate(sr.steps, 1):
            out.append(f"      {k}. {describe_move(st)}: {st.before}  ->  {st.after}   (Tp = {st.tp}, T1 = {st.t1})")
    elif sr.start_name:
        out.append(f"    найкраще початкове дерево — «{START_NAMES[sr.start_name]}», спуск його не покращив")
    out.append(f"    оцінено дерев: {sr.evaluations}; результат: {sr.best.tree_text}")
    s, s0 = sr.best.schedule, b.schedule
    if s.total < s0.total:
        verdict = f"покращення: Tp {s0.total} -> {s.total}"
    elif sr.improved:
        verdict = "Tp не змінився, але менше обмінів або кроків"
    else:
        verdict = "без покращення"
    out.append(f"    Tp = {s.total}, T1 = {s.sequential}, Ky = {s.speedup:.2f}, E = {s.efficiency:.2f} ({verdict})")
    return out


def format_result(res: Result, verbose: bool = True) -> str:
    out = [f"Вхідний вираз: {res.expr}"]
    if res.syntax_report:
        out += ["Вираз містить помилки (перевірка ЛР1), вибір форми не виконується:", res.syntax_report]
        return "\n".join(out)
    if res.parse_error:
        out.append(f"Помилка: {res.parse_error}")
        return "\n".join(out)
    out.append("Синтаксична перевірка (ЛР1): помилок не знайдено")
    if res.math_errors:
        out.append(f"Знайдено недопустимих операцій: {len(res.math_errors)}")
        out += [f"  {k}. {e}" for k, e in enumerate(res.math_errors, 1)]
        out.append("Вибір форми не виконується: виправте вказані терми.")
        return "\n".join(out)
    fs, sel, ev = res.forms, res.selection, res.evaluator
    out.append(f"Нормалізована форма (ЛР2): {to_str(res.normalized)}")
    out.append(describe_system(res.system))
    out.append(f"Множина форм: ЛР3 (винесення за дужки) — {fs.count('A')}, ЛР4 (розкриття дужок) — {fs.count('D')}, "
               f"ЛР4 (розкриття + винесення) — {fs.count('DA')}; разом різних форм: {len(fs.forms)} "
               f"({search_mode(fs)})")
    if not sel.best.schedule.tasks:
        out.append("Вираз не містить операцій — моделювати нічого.")
        return "\n".join(out)
    fast = sum(1 for c in sel.candidates if c.fast)
    out.append(f"Моделювання: швидка оцінка — {fast} форм, відкинуто за нижньою межею — {sel.pruned}, "
               f"повне моделювання (перебір команд) — {sel.refined}")
    ranked = sel.ranked()
    title = "Усі форми" if len(ranked) <= TABLE_ROWS else f"{TABLE_ROWS} найкращих форм"
    out.append(f"{title} (h — висота дерева ЛР2, межа — нижня межа Tp; * — лише швидка оцінка):")
    out.append(forms_table(ranked[:TABLE_ROWS]))
    mh, src, best = sel.min_height, sel.source, sel.best
    out.append(f"Вихідна форма (ЛР2): {metrics(src)}")
    out.append(f"Форма з мінімальною висотою дерева (критерій ЛР3–4) — №{mh.number} ({mh.code}), h = {mh.height}: "
               f"{metrics(mh)}")
    out.append(f"Оптимальна форма з множини — №{best.number} ({best.code}, {best.origin}), h = {best.height}: "
               f"{best.text}")
    out.append(f"  {metrics(best)}")
    if res.searches:
        out.append("Направлений пошук дерев (перегрупування за комутативним і асоціативним законами):")
        for sr in res.searches:
            out += format_search(sr)
    b = res.best
    s = b.schedule
    found = "направленим пошуком" if b is not best else "вибором з множини"
    out.append(f"ОПТИМАЛЬНИЙ ГРАФ для системи (знайдено {found}): форма №{b.number} ({b.code})")
    out.append(f"  Дерево: {b.tree_text}")
    if verbose:
        out.append(ascii_tree(b.tree))
        out.append("  Розклад:")
        out.append(steps_listing(s))
        out.append("  Діаграма Ганта (символ — операція ПЕ, ':' — крок обміну, '.' — простій):")
        out.append(text_gantt(s))
    out.append(f"  Висота {b.height}, операцій {b.ops}; {metrics(b)}")
    out.append(f"  Завантаження ПЕ: {utilisation(s)}"
               + (f" (найкоротший розклад задіює лише ПЕ1–ПЕ{s.used})" if s.used else ""))
    gain = src.schedule.total - s.total
    change = (f"на {gain} т. менше, у {src.schedule.total / s.total:.2f} раза швидше" if gain
              else "час не змінився")
    out.append(f"  Порівняно з деревом ЛР2 вихідної форми: Tp {src.schedule.total} -> {s.total} ({change}); "
               f"прискорення відносно послідовного виконання вихідної форми "
               f"T1(ЛР2)/Tp = {src.t1}/{s.total} = {src.t1 / s.total:.2f}")
    out.append(f"  Оцінено дерев: швидко — {ev.fast_runs}, повністю — {ev.full_runs}")
    out.append(f"Еквівалентність оптимального дерева вихідному виразу: {check_text(res.equivalent)}")
    msg = check_text(res.model_correct)
    if res.model_error:
        msg += f" ({res.model_error})"
    out.append(f"Перевірка розкладу на моделі пам'яті ПЕ ({CHECK_TRIALS} наборів змінних): {msg}")
    return "\n".join(out)


def summary_rows(results: list[tuple[str, Result]]) -> list[list[str]]:
    rows = []
    for name, res in results:
        if not res.ok or not res.best.schedule.tasks:
            continue
        sel, b = res.selection, res.best
        rows.append([name, str(len(res.forms.forms)), str(sel.source.tp), str(sel.min_height.tp), str(sel.best.tp),
                     str(res.search_best.tp if res.search_best else sel.best.tp), str(b.bound),
                     f"{b.schedule.speedup:.2f}", f"{b.schedule.efficiency:.2f}",
                     f"{sel.source.t1 / b.schedule.total:.2f}"])
    return rows


SUMMARY_HEAD = ["тест", "форм", "Tp ЛР2", "Tp мін.h", "Tp множ.", "Tp пошук", "межа", "Ky", "E", "Ky вих."]


def summary_table(results) -> str:
    rows = summary_rows(results)
    widths = [max(len(SUMMARY_HEAD[k]), *(len(r[k]) for r in rows)) for k in range(len(SUMMARY_HEAD))]
    line = lambda r: "  " + " | ".join(c.rjust(w) for c, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(SUMMARY_HEAD), "  " + "-+-".join("-" * w for w in widths)] + [line(r) for r in rows])


def save_forms(res: Result, path: Path):
    """Повна таблиця всіх форм множини з результатами моделювання."""
    sel = res.selection
    rows = sorted(sel.candidates, key=lambda c: c.number)
    lines = [f"Вираз: {res.expr}", describe_system(res.system),
             f"Форм: {len(rows)}; відкинуто за нижньою межею (без моделювання): {sel.pruned}",
             "Tp* — швидка оцінка (без перебору команд), Tp — повне моделювання; '-' — форма не моделювалась", ""]
    head = f"  {'№':>5} | {'звідки':<9} | {'h':>2} | {'T1':>3} | {'межа':>4} | {'Tp*':>3} | {'Tp':>3} | код | форма"
    lines.append(head)
    for c in rows:
        fast = str(c.fast.total) if c.fast else "-"
        full = str(c.full.total) if c.full else "-"
        lines.append(f"  {c.number:>5} | {c.origin:<9} | {c.height:>2} | {c.t1:>3} | {c.bound:>4} | {fast:>3} | "
                     f"{full:>3} | {c.code} | {c.text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_images(res: Result, directory: Path, name: str):
    directory.mkdir(parents=True, exist_ok=True)
    if not res.ok or not res.best.schedule.tasks:
        return
    sel = res.selection
    save_image(res.best.tree, str(directory / f"{name}_best_tree.png"))
    save_gantt(res.best.schedule, str(directory / f"{name}_best_gantt.png"))
    save_gantt(sel.source.schedule, str(directory / f"{name}_source_gantt.png"))


# запуск

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Вибір оптимальної форми арифметичного виразу для матричної системи")
    ap.add_argument("expr", nargs="*", help="вирази")
    ap.add_argument("--demo", action="store_true", help="прогнати всі тести")
    ap.add_argument("-p", "--processors", type=int, default=VARIANT.processors, help="кількість ПЕ (3)")
    ap.add_argument("-t", "--topology", choices=list(TOPOLOGIES), default=VARIANT.topology, help="топологія (star)")
    ap.add_argument("--transfer", type=int, default=VARIANT.transfer_time, help="тактів на одне пересилання (1)")
    ap.add_argument("--times", metavar="+,-,*,/", help="час операцій через кому, наприклад 1,1,2,4")
    ap.add_argument("--limit", type=int, default=LIMIT, help="після скількох форм пошук форм стає променевим")
    ap.add_argument("--no-search", action="store_true", help="без направленого пошуку дерев")
    ap.add_argument("--images", metavar="DIR", help="зберегти рисунки дерев і діаграм Ганта")
    ap.add_argument("--forms", metavar="DIR", help="зберегти повні таблиці форм у текстові файли")
    ap.add_argument("--brief", action="store_true", help="без дерева, розкладу та діаграми Ганта")
    args = ap.parse_args()
    op_time = dict(VARIANT.op_time)
    if args.times:
        op_time = dict(zip("+-*/", (int(x) for x in args.times.split(","))))
    system = System(args.processors, args.topology, args.transfer, op_time)

    if args.demo:
        cases = TESTS
    elif args.expr:
        cases = [(f"expr{k}", e, "") for k, e in enumerate(args.expr, 1)]
    else:
        while expr := input("Вираз (порожній рядок — вихід): "):
            res = process(expr, system, not args.no_search, args.limit)
            print(format_result(res, not args.brief), end="\n\n")
        return
    if args.images:
        Path(args.images).mkdir(parents=True, exist_ok=True)
        save_topology(system, str(Path(args.images) / "topology.png"))
    results = []
    for name, expr, comment in cases:
        if args.demo:
            print(f"===== Тест {name}. {comment} =====")
        res = process(expr, system, not args.no_search, args.limit)
        results.append((name, res))
        print(format_result(res, not args.brief), end="\n\n", flush=True)
        if args.images:
            save_images(res, Path(args.images), file_name(name))
        if args.forms and res.ok:
            Path(args.forms).mkdir(parents=True, exist_ok=True)
            save_forms(res, Path(args.forms) / f"forms_{file_name(name)}.txt")
    if len(results) > 1:
        print(f"===== Зведена таблиця (P = {system.processors}, «{TOPOLOGIES[system.topology]}», "
              f"τ = {system.transfer_time}) =====")
        print("Tp ЛР2 — дерево вихідної форми; Tp мін.h — форма з мінімальною висотою (критерій ЛР3–4);")
        print("Tp множ. — оптимальна форма множини; Tp пошук — після направленого пошуку дерев; межа — нижня межа Tp")
        print("оптимального дерева; Ky, E — для оптимального дерева; Ky вих. = T1 вихідної форми / Tp оптимального")
        print(summary_table(results))


if __name__ == "__main__":
    main()
