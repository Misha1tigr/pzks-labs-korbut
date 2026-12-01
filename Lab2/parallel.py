"""Побудова дерева паралельної форми мінімальної висоти та його перевірка."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction

from expr_ast import (Bin, Call, Index, Neg, Num, Prod, Sum, Var, children, count_ops,
                      height, is_constant)

# Правила злиття двох сусідніх елементів n-арної суми/добутку.
# (знак лівого, знак правого) -> (знак результату, операція, чи міняти місцями)
# Знак "+" / "*" — елемент додається / множиться, "-" / "/" — віднімається / ділиться.
SUM_RULES = {("+", "+"): ("+", "+", False), ("+", "-"): ("+", "-", False),
             ("-", "+"): ("+", "-", True), ("-", "-"): ("-", "+", False)}
PROD_RULES = {("*", "*"): ("*", "*", False), ("*", "/"): ("*", "/", False),
              ("/", "*"): ("*", "/", True), ("/", "/"): ("/", "*", False)}


def build(n):
    """Нормалізований вираз -> бінарне дерево мінімальної висоти."""
    match n:
        case Num() | Var():
            return n
        case Sum(items):
            return build_sum([(s, build(t)) for s, t in items])
        case Prod(items):
            op, tree = combine([(o, build(t)) for o, t in items], PROD_RULES)
            return Bin("/", Num(Fraction(1)), tree) if op == "/" else tree
        case Bin(op, l, r):
            return Bin(op, build(l), build(r))
        case Neg(x):
            return Neg(build(x))
        case Call(name, args):
            return Call(name, tuple(build(a) for a in args))
        case Index(base, args):
            return Index(build(base), tuple(build(a) for a in args))
    raise TypeError(n)


def build_sum(items: list):
    """Сума з уже побудованих доданків. Якщо всі доданки від'ємні (-a - b - c),
    унарний мінус потрібен обов'язково. Його можна поставити над усією сумою
    (-(a + b + c)) або над одним доданком ((-a) - b - c). Обираємо варіант
    з найменшою висотою; за рівності — мінус над коренем."""
    sign, tree = combine(items, SUM_RULES)
    if sign == "+":
        return tree
    best = negate(tree)
    if len(items) > 1:
        for i, (_, t) in enumerate(items):
            variant = items[:i] + [("+", negate(t))] + items[i + 1:]
            _, candidate = combine(variant, SUM_RULES)
            if height(candidate) < height(best):
                best = candidate
    return best


def negate(t):
    """Дерево мінімальної висоти, що обчислює -t. Мінус «опускається» туди,
    де він найдешевший: на константу (-5), у різницю (b - a замість -(a - b))
    або на один із множників ((-a)*b замість -(a*b))."""
    match t:
        case Num(v):
            return Num(-v)
        case Neg(x):
            return x
        case Bin("-", l, r):
            return Bin("-", r, l)
        case Bin("+", l, r):
            options = [Bin("-", negate(l), r), Bin("-", negate(r), l)]
        case Bin("*" | "/" as op, l, r):
            options = [Bin(op, negate(l), r), Bin(op, l, negate(r))]
        case _:
            return Neg(t)
    return min([Neg(t)] + options, key=height)


def combine(items: list, rules: dict):
    """Об'єднує послідовність (знак, піддерево) у бінарне дерево мінімальної висоти.

    Порядок операндів зберігається (переставляти терми — задача ЛР3, комутативний закон),
    тому шукаємо найкраще розбиття відрізка динамічним програмуванням:
        H(i, j) = min_k max(H(i, k), H(k+1, j)) + 1,   H(i, i) = висота i-го операнда.
    Серед рівних за висотою розбиттів обирається найбільш збалансоване за кількістю
    операндів — так ярус заповнюється максимальною кількістю операцій.
    """
    n = len(items)
    h = [height(t) for _, t in items]
    best: dict[tuple[int, int], tuple[int, int, int]] = {(i, i): (h[i], 0, -1) for i in range(n)}
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best[i, j] = min(
                (max(best[i, k][0], best[k + 1, j][0]) + 1, abs((k - i + 1) - (j - k)), -k)
                for k in range(i, j))

    def assemble(i: int, j: int):
        if i == j:
            return items[i]
        k = -best[i, j][2]
        (sl, left), (sr, right) = assemble(i, k), assemble(k + 1, j)
        sign, op, swap = rules[sl, sr]
        if swap:
            left, right = right, left
        return sign, Bin(op, left, right)

    return assemble(0, n - 1)


def lower_bound(heights: list[int]) -> int:
    """Нижня межа висоти дерева з операндами заданих висот (нерівність Крафта):
    піддерево висоти h займає 2^h «місць» серед 2^H листків повного дерева."""
    need = sum(2 ** x for x in heights)
    return max(max(heights), math.ceil(math.log2(need)))


# ------------------------------------------------------------ характеристики

@dataclass
class TreeStats:
    height: int
    operations: int
    widths: dict[int, int]  # ярус -> кількість операцій

    @property
    def max_width(self) -> int:
        return max(self.widths.values(), default=0)

    @property
    def speedup(self) -> float:
        return self.operations / self.height if self.height else 1.0

    @property
    def efficiency(self) -> float:
        return self.speedup / self.max_width if self.max_width else 1.0


def stats(tree) -> TreeStats:
    widths: dict[int, int] = {}

    def walk(n):
        ch = children(n)
        for c in ch:
            walk(c)
        if ch:
            lvl = height(n)
            widths[lvl] = widths.get(lvl, 0) + 1

    walk(tree)
    return TreeStats(height(tree), count_ops(tree), dict(sorted(widths.items())))


# ------------------------------------------------------------ обчислення

KNOWN_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp,
               "log": math.log, "ln": math.log, "sqrt": math.sqrt, "abs": abs}


def _pseudo(name: str, args: list[float]) -> float:
    """Детермінована «невідома» функція для перевірки еквівалентності."""
    return sum((k + 1.5) * a for k, a in enumerate(args)) + len(name) * 0.37


def evaluate(n, env: dict, exact: bool = False):
    ev = lambda x: evaluate(x, env, exact)  # noqa: E731
    match n:
        case Num(v):
            return v if exact else float(v)
        case Var(name):
            return env[name]
        case Neg(x):
            return -ev(x)
        case Bin(op, l, r):
            a, b = ev(l), ev(r)
            match op:
                case "+": return a + b
                case "-": return a - b
                case "*": return a * b
                case "/": return a / b
                case "%": return a % b
                case "//": return a // b
                case "^":
                    if exact and b.denominator == 1:
                        return a ** int(b)
                    return float(a) ** float(b)
        case Sum(items):
            return sum(ev(t) if s == "+" else -ev(t) for s, t in items)
        case Prod(items):
            acc = 1
            for o, t in items:
                acc = acc * ev(t) if o == "*" else acc / ev(t)
            return acc
        case Call(name, args):
            vals = [ev(a) for a in args]
            f = KNOWN_FUNCS.get(name)
            return f(*vals) if f and len(vals) == 1 else _pseudo(name, vals)
        case Index(base, args):
            return _pseudo("[]", [ev(base)] + [ev(a) for a in args])
    raise TypeError(n)


def constant_value(n) -> Fraction | None:
    if not is_constant(n):
        return None
    try:
        v = evaluate(n, {}, exact=True)
    except ZeroDivisionError:
        return None
    return v if isinstance(v, Fraction) else Fraction(v)


def equivalent(a, b, names: set[str], trials: int = 20, seed: int = 2026) -> bool | None:
    """Порівнює значення двох виразів на випадкових наборах змінних.
    None — жоден набір не вдалося обчислити (наприклад, через ділення на нуль)."""
    rng = random.Random(seed)
    checked = 0
    for _ in range(trials):
        env = {v: rng.uniform(0.5, 3.0) for v in sorted(names)}
        try:
            x, y = float(evaluate(a, env)), float(evaluate(b, env))
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9):
            return False
        checked += 1
    return True if checked else None
