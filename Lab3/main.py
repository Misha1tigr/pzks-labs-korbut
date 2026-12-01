"""ЛР3: множина еквівалентних форм арифметичного виразу за асоціативним законом
(винесення спільного множника за дужки  ab + ac = a(b + c))."""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from forms import BEAM, LIMIT, Exploration, Form, explore
from graph_view import save_graph
from lab2_bridge import (Bin, Call, Index, Neg, Num, ParseError, Var, ascii_tree, check_syntax, equivalent,
                         level_table, normalize, parse, save_image, simplify, stats, to_str, variables)

TESTS = [
    ("A1", "a*b+a*c+b*c", "Спільні множники в різних парах доданків"),
    ("A2", "a*(b-2)+c*(b-2)", "Спільний множник — вираз у дужках"),
    ("A3", "a*b-2*a+b*c-c*2", "Винесення в кілька кроків"),
    ("A4", "a/b-c/b+2/b", "Спільний дільник"),
    ("A5", "a/(b-1)-c/(b-1)+2/(b-1)-t", "Спільний дільник — вираз у дужках"),
    ("A6", "a-b*k+b*t-f*f*5.9+f*q+g*f*5.9-g*q-f/(d+q-w)-g/(d+q-w)", "Складний вираз"),
    ("A7", "a-b*k+b*t-b*f*f*5.9+b*f*q+b*g*f*5.9-b*g*q-b*w/p+b*y*m/p-b*y/p-x*x/(d+q-w)"
           "+3*x/(d+q-w)+3*x/(d+q-w)+3*3/(d+q-w)", "Складний вираз з великою кількістю форм"),
    ("B1", "a*(b-c)+d*(c-b)", "Множники, що відрізняються знаком: (c - b) = -(b - c)"),
    ("B2", "sin(x*y+x*z)+2*a+2*b", "Сума всередині аргументу функції"),
]
TABLE_ROWS = 12


@dataclass
class Result:
    expr: str
    syntax_report: str | None = None
    parse_error: str | None = None
    math_errors: list = field(default_factory=list)
    source: object = None
    exploration: Exploration | None = None
    equivalent: bool | None = None
    all_equivalent: bool | None = None

    @property
    def ok(self) -> bool:
        return self.exploration is not None


def process(expr: str, limit: int = LIMIT, beam: int = BEAM, check_all: bool = False) -> Result:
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
    res.exploration = explore(normalized, limit, beam)
    names = variables(res.source)
    res.equivalent = equivalent(res.source, res.exploration.best.tree, names)
    if check_all:
        res.all_equivalent = all(equivalent(res.source, f.tree, names, trials=5)
                                 for f in res.exploration.forms.values())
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
    src, best, cheap = ex.source, ex.best, ex.fewest_ops
    out.append(f"Нормалізована форма (ЛР2): {src.text}")
    out.append(f"Дерево вихідної форми: висота {src.height}, операцій {src.ops}")
    mode = ("повний перебір" if ex.exhaustive else
            f"обмежений перебір: після {LIMIT} форм на кожен наступний крок переходять {BEAM} найкращих")
    out.append(f"Знайдено еквівалентних форм: {len(ex.forms)} ({mode})")
    ranked = ex.ranked()
    if len(ranked) <= TABLE_ROWS:
        out.append("Усі форми (від найкращої до найгіршої):")
    else:
        out.append(f"{TABLE_ROWS} найкращих форм:")
    out.append(forms_table(ranked[:TABLE_ROWS]))

    out.append(f"Найкраща форма (мінімальна висота, далі — мінімум операцій): {best.text}")
    chain = ex.chain(best)
    if len(chain) > 1:
        out.append("Послідовність перетворень:")
        for k, mv in enumerate(best.steps, 1):
            out.append(f"  крок {k}: винесено {mv.label}:  {mv.before}  ->  {mv.after}")
            out.append(f"          {chain[k].text}")
    else:
        out.append("Винесення за дужки не зменшує висоту дерева, вихідна форма вже найкраща.")
    out += describe_tree(best)
    out.append(f"Порівняння з вихідною формою: висота {src.height} -> {best.height}, "
               f"операцій {src.ops} -> {best.ops}")
    if src.height:
        out.append(f"Прискорення відносно послідовного обчислення вихідного виразу: "
                   f"T1/Tp = {src.ops}/{best.height} = {src.ops / best.height:.2f}")
    if cheap.key != best.key:
        out.append(f"Форма з найменшою кількістю операцій: {cheap.text}  "
                   f"(висота {cheap.height}, операцій {cheap.ops}, код {cheap.code})")
    out.append(f"Еквівалентність найкращої форми вихідному виразу: {check_text(res.equivalent)}")
    if res.all_equivalent is not None:
        out.append(f"Еквівалентність усіх {len(ex.forms)} форм вихідному виразу: {check_text(res.all_equivalent)}")
    return "\n".join(out)


def save_forms(res: Result, path: Path):
    """Повна множина знайдених форм у текстовому файлі."""
    ex = res.exploration
    lines = [f"Вираз: {res.expr}", f"Знайдено форм: {len(ex.forms)}", "",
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
    files = [directory / f"{name}_source.png", directory / f"{name}_best.png"]
    save_image(fresh(ex.source.tree), str(files[0]))
    save_image(fresh(ex.best.tree), str(files[1]))
    if len(ex.forms) <= 10:
        files.append(directory / f"{name}_graph.png")
        save_graph(ex, str(files[-1]))
    return files


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Еквівалентні форми виразу: винесення спільного множника за дужки")
    ap.add_argument("expr", nargs="*", help="вирази для перетворення")
    ap.add_argument("--demo", action="store_true", help="прогнати тести з пам'ятки (А1–А7) і додаткові")
    ap.add_argument("--images", metavar="DIR", help="зберегти рисунки дерев і графів перетворень")
    ap.add_argument("--forms", metavar="DIR", help="зберегти повні списки форм у текстові файли")
    args = ap.parse_args()

    if args.demo:
        cases = TESTS
    elif args.expr:
        cases = [(f"expr{k}", e, "") for k, e in enumerate(args.expr, 1)]
    else:
        cases = []
        while expr := input("Вираз (порожній рядок — вихід): "):
            print(format_result(process(expr, check_all=True)), end="\n\n")
    for name, expr, comment in cases:
        if args.demo:
            print(f"===== Тест {name}. {comment} =====")
        res = process(expr, check_all=True)
        print(format_result(res), end="\n\n")
        if res.ok and args.images:
            save_images(res, Path(args.images), name)
        if res.ok and args.forms:
            Path(args.forms).mkdir(parents=True, exist_ok=True)
            save_forms(res, Path(args.forms) / f"forms_{name}.txt")


if __name__ == "__main__":
    main()
