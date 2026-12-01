"""ЛР2: побудова дерева паралельної форми арифметичного виразу."""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from expr_ast import fmt_number, height, is_constant, to_str, variables
from expr_parser import ParseError, parse
from lab1_bridge import check_syntax
from parallel import build, constant_value, equivalent, stats
from transform import normalize, simplify
from tree_view import ascii_tree, level_table, save_image

TESTS = [
    ("М1", "a+b+c+d+e+f+g+h", "Перевірка паралельності додавання"),
    ("М2", "a-b-c-d-e-f-g-h", "Перевірка розпаралелювання віднімання"),
    ("М3", "a/b/c/d/e/f/g/h", "Перевірка розпаралелювання ділення"),
    ("М4", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j", "Перевірка пріоритетності"),
    ("P1", "a+(b+c+d+(e+f)+g)+h", "Розкриття дужок з плюсом (це те саме, що вираз М1)"),
    ("P2", "a-((b-c-d)-(e-f)-g)-h", "Розкриття дужок з мінусом: a-b+c+d+e-f+g-h"),
    ("E1", "5040/8/7/6/5/4/3/2", "Очікується 0.125"),
    ("E2", "10-9-8-7-6-5-4-3-2-1", "Очікується -35"),
    ("E3", "64-(32-16)-8-(4-2-1)", "Очікується 39"),
    ("S1", "-(-i)/1.0 + 0 - 0*k*h + 2 - 4.8/2 + 1*e/2", "Спрощення виразу"),
    ("S2", "a*2/0 + b/(b+b*0-1*b) - 1/(c*2*4.76*(1-2+1))", "Ділення на 0 (усі 3 терми)"),
]


@dataclass
class Result:
    expr: str
    syntax_report: str | None = None
    parse_error: str | None = None
    math_errors: list = field(default_factory=list)
    normalized: object = None
    tree: object = None
    simplified: object = None
    simplified_tree: object = None
    sequential_height: int = 0
    value: object = None
    equivalent: bool | None = None
    simplified_equivalent: bool | None = None

    @property
    def ok(self) -> bool:
        return not (self.syntax_report or self.parse_error or self.math_errors)


def process(expr: str) -> Result:
    res = Result(expr)
    res.syntax_report = check_syntax(expr)
    if res.syntax_report:
        return res
    try:
        source = parse(expr)
    except ParseError as e:
        res.parse_error = str(e)
        return res
    res.sequential_height = height(source)
    res.normalized = normalize(source)
    res.simplified, res.math_errors = simplify(res.normalized)
    if res.math_errors:
        return res
    names = variables(source)
    res.tree = build(res.normalized)
    res.equivalent = equivalent(source, res.tree, names)
    res.value = constant_value(res.tree)
    if to_str(res.simplified) != to_str(res.normalized):
        # для сталого виразу достатньо значення, дерево з однієї константи не будуємо
        res.simplified_tree = res.simplified if is_constant(res.simplified) else build(res.simplified)
        res.simplified_equivalent = equivalent(source, res.simplified_tree, names)
    return res


def describe_tree(tree, title: str) -> list[str]:
    st = stats(tree)
    widths = ", ".join(f"{k}: {v}" for k, v in st.widths.items()) or "—"
    return [
        f"{title}: {to_str(tree, full=True)}",
        "Ярусна таблиця дерева:",
        level_table(tree),
        "Дерево:",
        ascii_tree(tree),
        f"Висота (кількість ярусів операцій): {st.height}",
        f"Кількість операцій: {st.operations}; операцій по ярусах — {widths}; "
        f"максимальна ширина: {st.max_width}",
        f"Прискорення T1/Tp = {st.operations}/{st.height} = {st.speedup:.2f}; "
        f"ефективність при {st.max_width} процесорах: {st.efficiency:.2f}",
    ]


def check_text(flag) -> str:
    return {True: "так", False: "НІ", None: "не вдалося перевірити"}[flag]


def format_result(res: Result) -> str:
    out = [f"Вхідний вираз: {res.expr}"]
    if res.syntax_report:
        out += ["Вираз містить помилки (перевірка ЛР1), дерево не будується:", res.syntax_report]
        return "\n".join(out)
    if res.parse_error:
        out.append(f"Помилка: {res.parse_error}")
        return "\n".join(out)
    out.append("Синтаксична перевірка (ЛР1): помилок не знайдено")
    out.append(f"Після розкриття дужок: {to_str(res.normalized)}")
    if res.math_errors:
        out.append(f"Знайдено недопустимих операцій: {len(res.math_errors)}")
        out += [f"  {k}. {e}" for k, e in enumerate(res.math_errors, 1)]
        out.append("Дерево не будується: виправте вказані терми.")
        return "\n".join(out)
    out.append(f"Висота дерева послідовного (зліва направо) обчислення: {res.sequential_height}")
    out += describe_tree(res.tree, "Паралельна форма")
    if res.value is not None:
        out.append(f"Значення виразу: {fmt_number(res.value)}")
    out.append(f"Еквівалентність вихідному виразу: {check_text(res.equivalent)}")
    if res.simplified_tree is not None:
        out.append(f"Спрощений вираз: {to_str(res.simplified)}")
        if not is_constant(res.simplified_tree):
            out += describe_tree(res.simplified_tree, "Паралельна форма спрощеного виразу")
        out.append(f"Еквівалентність спрощеного виразу вихідному: {check_text(res.simplified_equivalent)}")
    else:
        out.append("Спрощення: вираз не змінюється")
    return "\n".join(out)


def save_images(res: Result, directory: Path, name: str):
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    if res.tree is not None:
        path = directory / f"{name}.png"
        save_image(res.tree, str(path))
        files.append(path)
    if res.simplified_tree is not None and not is_constant(res.simplified_tree):
        path = directory / f"{name}_simplified.png"
        save_image(res.simplified_tree, str(path))
        files.append(path)
    return files


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Побудова дерева паралельної форми арифметичного виразу")
    ap.add_argument("expr", nargs="*", help="вирази для розпаралелювання")
    ap.add_argument("--demo", action="store_true", help="прогнати тести з пам'ятки")
    ap.add_argument("--images", metavar="DIR", help="зберегти рисунки дерев у каталог")
    args = ap.parse_args()

    if args.demo:
        cases = TESTS
    elif args.expr:
        cases = [(f"expr{k}", e, "") for k, e in enumerate(args.expr, 1)]
    else:
        cases = []
        while expr := input("Вираз (порожній рядок — вихід): "):
            res = process(expr)
            print(format_result(res), end="\n\n")
    for name, expr, comment in cases:
        if args.demo:
            print(f"===== Тест {name}. {comment} =====")
        res = process(expr)
        print(format_result(res), end="\n\n")
        if args.images:
            save_images(res, Path(args.images), name)


if __name__ == "__main__":
    main()
