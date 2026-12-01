"""ЛР4: множина еквівалентних форм арифметичного виразу за дистрибутивним законом
(розкриття дужок  a(b + c) = ab + ac). Додатково — комбінований пошук, у якому розкриття
дужок чергується з винесенням спільного множника (асоціативний закон з ЛР3)."""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from forms import BEAM, LIMIT, MAX_DEPTH, Exploration, Form, explore
from graph_view import save_graph
from lab2_bridge import (Bin, Call, Index, Neg, Num, ParseError, Var, ascii_tree, check_syntax, equivalent,
                         level_table, normalize, parse, save_image, simplify, stats, to_str, variables)

TESTS = [
    ("Д1", "a*(b+c-1)*d", "Дужка між двома множниками"),
    ("Д2", "(a-c)*(b-k+1)", "Добуток двох дужок"),
    ("Д3", "(1-d)/(a+b-2)/e", "Дужка в чисельнику і в знаменнику"),
    ("Д4", "a-b*(k-t)-(f-g)*(f*5.9-q)-(f+g)/(d+q-w)", "Кілька дужок у сумі"),
    ("Д5", "a-b*(k-t+(f-g)*(f*5.9-q)+(w-y*(m-1))/p)-(x-3)*(x+3)/(d+q-w)", "Вкладені дужки"),
    ("П1", "(a-c)*k+(b-c)*t-(a-t)*x", "Приклад з пам'ятки: розкриття, потім винесення"),
    ("В1", "a*(b+c*(d+e*(f+g)))", "Глибоко вкладені дужки"),
    ("В2", "sin((x+1)*y)+(a+b)/(c+d)", "Дужка в аргументі функції та дужка над дільником"),
]
FILE_NAMES = {"Д": "D", "П": "P", "В": "V"}
TABLE_ROWS = 12
EQUAL_ROWS = 5
LAW_NAMES = {"D": "розкриття дужок (дистрибутивний закон)",
             "DA": "розкриття дужок і винесення за дужки (дистрибутивний + асоціативний закони)"}


def file_name(name: str) -> str:
    return "".join(FILE_NAMES.get(ch, ch) for ch in name)


@dataclass
class Result:
    expr: str
    syntax_report: str | None = None
    parse_error: str | None = None
    math_errors: list = field(default_factory=list)
    source: object = None
    exploration: Exploration | None = None       # основний режим: лише розкриття дужок
    combined: Exploration | None = None          # комбінований режим: розкриття + винесення
    equivalent: bool | None = None
    all_equivalent: bool | None = None

    @property
    def ok(self) -> bool:
        return self.exploration is not None


def process(expr: str, combined: bool = False, check_all: bool = False) -> Result:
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
    res.exploration = explore(normalized, "D")
    if combined:
        res.combined = explore(normalized, "DA")
    names = variables(res.source)
    explorations = [ex for ex in (res.exploration, res.combined) if ex]
    res.equivalent = all(equivalent(res.source, ex.best.tree, names) for ex in explorations)
    if check_all:
        res.all_equivalent = all(equivalent(res.source, f.tree, names, trials=5)
                                 for ex in explorations for f in ex.forms.values())
    return res


def check_text(flag) -> str:
    return {True: "так", False: "НІ", None: "не вдалося перевірити"}[flag]


def forms_table(rows: list[Form]) -> str:
    code_w = max(len("код"), *(len(f.code) for f in rows))
    out = [f"  {'№':>5} | {'код':<{code_w}} | висота | операцій | форма"]
    for f in rows:
        out.append(f"  {f.number:>5} | {f.code:<{code_w}} | {f.height:^6} | {f.ops:^8} | {f.text}")
    return "\n".join(out)


def describe_tree(form: Form) -> list[str]:
    st = stats(form.tree)
    widths = ", ".join(f"{k}: {v}" for k, v in st.widths.items()) or "—"
    return [
        f"Паралельна форма: {to_str(form.tree, full=True)}",
        "Ярусна таблиця дерева:",
        level_table(form.tree),
        "Дерево:",
        ascii_tree(form.tree),
        f"Висота: {st.height}; кількість операцій: {st.operations}; операцій по ярусах — {widths}; "
        f"максимальна ширина: {st.max_width}",
    ]


def describe_steps(ex: Exploration, form: Form) -> list[str]:
    out = []
    chain = ex.chain(form)
    for k, mv in enumerate(form.steps, 1):
        verb = "розкрито" if mv.law == "D" else "винесено"
        what = f"дужку на {mv.label}" if mv.law == "D" and not mv.label.startswith("÷") else mv.label
        if mv.law == "D" and mv.label.startswith("÷"):
            what = f"дужку в знаменнику на {mv.label[1:]}"
        out.append(f"  крок {k} ({mv.law}): {verb} {what}:  {mv.before}  ->  {mv.after}")
        out.append(f"          {chain[k].text}")
    return out


def search_mode(ex: Exploration) -> str:
    if ex.exhaustive:
        return "повний перебір"
    return (f"обмежений перебір: після {LIMIT} форм на кожен наступний крок переходять {BEAM} найкращих"
            + (f", не більше {MAX_DEPTH} кроків" if len(ex.laws) > 1 else ""))


def format_result(res: Result) -> str:
    out = [f"Вхідний вираз: {res.expr}"]
    if res.syntax_report:
        out += ["Вираз містить помилки (перевірка ЛР1), перетворення не виконуються:", res.syntax_report]
        return "\n".join(out)
    if res.parse_error:
        out.append(f"Помилка: {res.parse_error}")
        return "\n".join(out)
    out.append("Синтаксична перевірка (ЛР1): помилок не знайдено")
    if res.math_errors:
        out.append(f"Знайдено недопустимих операцій: {len(res.math_errors)}")
        out += [f"  {k}. {e}" for k, e in enumerate(res.math_errors, 1)]
        return "\n".join(out)

    ex = res.exploration
    src, best, cheap, full = ex.source, ex.best, ex.fewest_ops, ex.expanded
    out.append(f"Нормалізована форма (ЛР2): {src.text}")
    out.append(f"Дерево вихідної форми: висота {src.height}, операцій {src.ops}")
    out.append(f"Перетворення: {LAW_NAMES['D']}")
    out.append(f"Знайдено еквівалентних форм: {len(ex.forms)} ({search_mode(ex)})")
    ranked = ex.ranked()
    out.append("Усі форми (від найкращої до найгіршої):" if len(ranked) <= TABLE_ROWS
               else f"{TABLE_ROWS} найкращих форм:")
    out.append(forms_table(ranked[:TABLE_ROWS]))
    if full is not None and full.key != src.key:
        out.append(f"Повністю розкрита форма ({full.code}): {full.text}  "
                   f"(висота {full.height}, операцій {full.ops})")

    out.append(f"Найкраща форма (мінімальна висота, далі — мінімум операцій): {best.text}")
    if best.steps:
        out.append("Послідовність перетворень:")
        out += describe_steps(ex, best)
    else:
        out.append("Розкриття дужок не зменшує висоту дерева, вихідна форма вже найкраща.")
    out += describe_tree(best)
    out.append(f"Порівняння з вихідною формою: висота {src.height} -> {best.height}, "
               f"операцій {src.ops} -> {best.ops}")
    if best.height:
        out.append(f"Прискорення відносно послідовного обчислення вихідного виразу: "
                   f"T1/Tp = {src.ops}/{best.height} = {src.ops / best.height:.2f}")
    if cheap.key != best.key:
        out.append(f"Форма з найменшою кількістю операцій: {cheap.text}  "
                   f"(висота {cheap.height}, операцій {cheap.ops}, код {cheap.code})")

    if res.combined:
        cx = res.combined
        cb = cx.best
        out.append("")
        out.append(f"Комбінований пошук — {LAW_NAMES['DA']}:")
        out.append(f"Знайдено еквівалентних форм: {len(cx.forms)} ({search_mode(cx)})")
        out.append(f"Найкраща форма ({cb.code}): {cb.text}  (висота {cb.height}, операцій {cb.ops})")
        if cb.steps:
            out.append("Послідовність перетворень:")
            out += describe_steps(cx, cb)
        same = [f for f in cx.ranked() if (f.height, f.ops) == (cb.height, cb.ops) and f.key != cb.key]
        if same:
            out.append(f"Рівноцінних форм (висота {cb.height}, операцій {cb.ops}): ще {len(same)}, наприклад:")
            out += [f"  {f.code}: {f.text}" for f in same[:EQUAL_ROWS]]
        if (cb.height, cb.ops) < (best.height, best.ops):
            out.append(f"Комбінування законів покращило результат: висота {best.height} -> {cb.height}, "
                       f"операцій {best.ops} -> {cb.ops}")
        else:
            out.append("Комбінування законів не покращило результат розкриття дужок.")

    out.append(f"Еквівалентність найкращої форми вихідному виразу: {check_text(res.equivalent)}")
    if res.all_equivalent is not None:
        total = len(ex.forms) + (len(res.combined.forms) if res.combined else 0)
        out.append(f"Еквівалентність усіх {total} знайдених форм вихідному виразу: {check_text(res.all_equivalent)}")
    return "\n".join(out)


def save_forms(res: Result, path: Path):
    """Повна множина знайдених форм у текстовому файлі."""
    lines = [f"Вираз: {res.expr}"]
    for ex in (res.exploration, res.combined):
        if ex is None:
            continue
        lines += ["", f"Перетворення: {LAW_NAMES[ex.laws]}", f"Знайдено форм: {len(ex.forms)} ({search_mode(ex)})",
                  "Форми в порядку знаходження (номер = порядок обходу в ширину):",
                  forms_table(list(ex.forms.values()))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fresh(n):
    """Копія дерева без спільних вузлів. Через кешування побудови однакові піддерева (наприклад,
    дві змінні b) є одним об'єктом, а рисунок ЛР2 розміщує вузли за id, тому їх треба розділити."""
    match n:
        case Bin(op, l, r):
            return Bin(op, fresh(l), fresh(r))
        case Neg(x):
            return Neg(fresh(x))
        case Call(name, args):
            return Call(name, tuple(fresh(a) for a in args))
        case Index(base, args):
            return Index(fresh(base), tuple(fresh(a) for a in args))
        case Num(value, text):
            return Num(value, text)
        case Var(name):
            return Var(name)
    raise TypeError(n)


def save_images(res: Result, directory: Path, name: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    ex = res.exploration
    name = file_name(name)
    files = [directory / f"{name}_source.png", directory / f"{name}_best.png"]
    save_image(fresh(ex.source.tree), str(files[0]))
    save_image(fresh(ex.best.tree), str(files[1]))
    if ex.expanded is not None and ex.expanded.key not in (ex.source.key, ex.best.key):
        files.append(directory / f"{name}_expanded.png")
        save_image(fresh(ex.expanded.tree), str(files[-1]))
    if len(ex.forms) <= 10:
        files.append(directory / f"{name}_graph.png")
        save_graph(ex, str(files[-1]))
    if res.combined and res.combined.best.key != ex.best.key:
        files.append(directory / f"{name}_combined.png")
        save_image(fresh(res.combined.best.tree), str(files[-1]))
    return files


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Еквівалентні форми виразу: розкриття дужок a(b + c) = ab + ac")
    ap.add_argument("expr", nargs="*", help="вирази для перетворення")
    ap.add_argument("--demo", action="store_true", help="прогнати тести з пам'ятки (Д1–Д5) і додаткові")
    ap.add_argument("--combined", action="store_true",
                    help="додатково шукати форми, чергуючи розкриття дужок з винесенням за дужки (у --demo завжди)")
    ap.add_argument("--images", metavar="DIR", help="зберегти рисунки дерев і графів перетворень")
    ap.add_argument("--forms", metavar="DIR", help="зберегти повні списки форм у текстові файли")
    args = ap.parse_args()

    combined = args.combined or args.demo
    if args.demo:
        cases = TESTS
    elif args.expr:
        cases = [(f"expr{k}", e, "") for k, e in enumerate(args.expr, 1)]
    else:
        cases = []
        while expr := input("Вираз (порожній рядок — вихід): "):
            print(format_result(process(expr, combined, check_all=True)), end="\n\n")
    for name, expr, comment in cases:
        if args.demo:
            print(f"===== Тест {name}. {comment} =====")
        res = process(expr, combined, check_all=True)
        print(format_result(res), end="\n\n")
        if res.ok and args.images:
            save_images(res, Path(args.images), name)
        if res.ok and args.forms:
            Path(args.forms).mkdir(parents=True, exist_ok=True)
            save_forms(res, Path(args.forms) / f"forms_{file_name(name)}.txt")


if __name__ == "__main__":
    main()
