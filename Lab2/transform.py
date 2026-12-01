"""Нормалізація (розкриття дужок, заміна - та / на n-арні суми й добутки)
та спрощення виразу з виявленням ділення на нуль."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from expr_ast import (Bin, Call, Index, Neg, Num, Prod, Sum, Var, is_terminating,
                      to_str)

FLIP = {"+": "-", "-": "+", "*": "/", "/": "*"}


# ------------------------------------------------------------ допоміжні

def sum_items(node, sign: str) -> list:
    """Доданки вузла з урахуванням знака перед ним: a - (b - c) -> +a, -b, +c."""
    if isinstance(node, Sum):
        return [(s if sign == "+" else FLIP[s], t) for s, t in node.items]
    return [(sign, node)]


def prod_items(node, op: str) -> list:
    """Множники вузла з урахуванням операції перед ним: a / (b / c) -> *a, /b, *c."""
    if isinstance(node, Prod):
        return [(o if op == "*" else FLIP[o], t) for o, t in node.items]
    return [(op, node)]


def split_sign(node):
    """-(x) -> (True, x); інакше (False, node)."""
    if isinstance(node, Sum) and len(node.items) == 1:
        s, t = node.items[0]
        return s == "-", t
    return False, node


def make_sum(items: list):
    if not items:
        return Num(Fraction(0))
    if len(items) == 1 and items[0][0] == "+":
        return items[0][1]
    return Sum(tuple(items))


def make_prod(items: list, negative: bool = False):
    if not items:
        node = Num(Fraction(1))
    elif len(items) == 1 and items[0][0] == "*":
        node = items[0][1]
    else:
        if items[0][0] == "/":
            items = [("*", Num(Fraction(1)))] + items
        node = Prod(tuple(items))
    return Sum((("-", node),)) if negative else node


# ------------------------------------------------------------ нормалізація

def normalize(n):
    """Розкриває дужки з + та - (і з * та /), переносить унарний мінус
    на рівень суми та збирає ланцюжки однакового пріоритету в n-арні вузли."""
    match n:
        case Num() | Var():
            return n
        case Neg(x):
            return make_sum(sum_items(normalize(x), "-"))
        case Bin("+" | "-" as op, l, r):
            return make_sum(sum_items(normalize(l), "+") + sum_items(normalize(r), op))
        case Bin("*" | "/" as op, l, r):
            negative, items = False, []
            for factor, fop in ((l, "*"), (r, op)):
                neg, factor = split_sign(normalize(factor))
                negative ^= neg
                items += prod_items(factor, fop)
            return make_prod(items, negative)
        case Bin(op, l, r):
            return Bin(op, normalize(l), normalize(r))
        case Call(name, args):
            return Call(name, tuple(normalize(a) for a in args))
        case Index(base, args):
            return Index(normalize(base), tuple(normalize(a) for a in args))
    raise TypeError(n)


# ------------------------------------------------------------ спрощення

@dataclass
class MathError:
    term: str
    detail: str

    def __str__(self):
        return f"Ділення на нуль у термі «{self.term}»: {self.detail}"


def const_node(c: Fraction):
    """Невід'ємна константа; нескінченний дріб записується як p/q."""
    if c.denominator == 1 or is_terminating(c.denominator):
        return Num(c)
    return Prod((("*", Num(Fraction(c.numerator))), ("/", Num(Fraction(c.denominator)))))


def build_term(coef: Fraction, rest: list):
    """Терм coef * rest, де rest — нечислові множники."""
    negative = coef < 0
    coef = abs(coef)
    if not rest:
        node = const_node(coef)
        return Sum((("-", node),)) if negative else node
    p, q = coef.numerator, coef.denominator
    head, tail = [], []
    if q == 1:
        if p != 1:
            head = [("*", Num(Fraction(p)))]
    elif p == 1:
        tail = [("/", Num(Fraction(q)))]
    elif is_terminating(q):
        head = [("*", Num(coef))]
    else:
        head, tail = [("*", Num(Fraction(p)))], [("/", Num(Fraction(q)))]
    return make_prod(head + list(rest) + tail, negative)


def decompose(t) -> tuple[Fraction, list]:
    """Терм -> (числовий коефіцієнт, нечислові множники)."""
    if isinstance(t, Num):
        return t.value, []
    if isinstance(t, Prod):
        coef, rest = Fraction(1), []
        for o, f in t.items:
            if isinstance(f, Num):
                coef = coef * f.value if o == "*" else coef / f.value
            else:
                rest.append((o, f))
        return coef, rest
    return Fraction(1), [("*", t)]


def like_key(rest: list) -> tuple:
    """Ключ подібних доданків: множники без урахування порядку (a*b ~ b*a)."""
    return tuple(sorted(o + to_str(f) for o, f in rest))


class Simplifier:
    """Згортання констант, тотожності x*1, x+0, x*0, подібні доданки,
    виявлення ділення на нуль (у тому числі на вираз, що спрощується до 0)."""

    def __init__(self):
        self.errors: list[MathError] = []

    def simplify(self, n):
        match n:
            case Num() | Var():
                return n
            case Sum():
                return self._sum(n)
            case Prod():
                return self._prod(n)
            case Bin():
                return self._bin(n)
            case Neg(x):
                return make_sum(sum_items(self.simplify(x), "-"))
            case Call(name, args):
                return Call(name, tuple(self.simplify(a) for a in args))
            case Index(base, args):
                return Index(self.simplify(base), tuple(self.simplify(a) for a in args))
        raise TypeError(n)

    def _div_zero(self, term, divisor):
        shown = to_str(divisor)
        detail = "дільник 0" if shown == "0" else f"дільник «{shown}» дорівнює 0"
        self.errors.append(MathError(to_str(term), detail))

    def _sum(self, n: Sum):
        items = []
        for s, t in n.items:
            items += sum_items(self.simplify(t), s)
        groups: dict[tuple, list] = {}
        for s, t in items:
            coef, rest = decompose(t)
            key = like_key(rest)
            if key not in groups:
                groups[key] = [Fraction(0), rest]
            groups[key][0] += coef if s == "+" else -coef
        out = []
        for coef, rest in groups.values():
            if coef != 0:
                out += sum_items(build_term(coef, rest), "+")
        return make_sum(out)

    def _prod(self, n: Prod):
        coef, rest, negative = Fraction(1), [], False
        for op, original in n.items:
            neg, f = split_sign(self.simplify(original))
            negative ^= neg
            for o, g in prod_items(f, op):
                if isinstance(g, Num):
                    if o == "*":
                        coef *= g.value
                    elif g.value == 0:
                        self._div_zero(n, original)
                    else:
                        coef /= g.value
                else:
                    rest.append((o, g))
        if coef == 0:
            return Num(Fraction(0))
        return build_term(-coef if negative else coef, rest)

    def _bin(self, n: Bin):
        l, r = self.simplify(n.left), self.simplify(n.right)
        lv = l.value if isinstance(l, Num) else None
        rv = r.value if isinstance(r, Num) else None
        if n.op == "^":
            if rv == 0:
                return Num(Fraction(1))
            if rv == 1:
                return l
            if lv is not None and rv is not None and rv.denominator == 1:
                if lv == 0 and rv < 0:
                    self._div_zero(n, Bin("^", l, r))
                    return Bin("^", l, r)
                return Num(lv ** rv)
        elif n.op in ("%", "//"):
            if rv == 0:
                self._div_zero(n, n.right)
            elif lv is not None and rv is not None:
                return Num(Fraction(lv % rv if n.op == "%" else lv // rv))
        return Bin(n.op, l, r)


def simplify(n) -> tuple[object, list[MathError]]:
    s = Simplifier()
    result = s.simplify(n)
    return result, s.errors
