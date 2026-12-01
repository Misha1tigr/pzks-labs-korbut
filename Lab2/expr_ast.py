"""Вузли дерева виразу та їх текстове представлення.

Num, Var, Call, Index, Neg, Bin — звичайне (бінарне) дерево, яке будує парсер
і яке є результатом розпаралелювання.
Sum, Prod — n-арні вузли нормалізованої форми:
  Sum  = ±t1 ± t2 ± ... (знак кожного доданка зберігається окремо),
  Prod = f1 */ f2 */ ... (операція * чи / зберігається для кожного множника).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction


@dataclass(frozen=True)
class Num:
    value: Fraction
    text: str = ""

    def __str__(self):
        return self.text or fmt_number(self.value)


@dataclass(frozen=True)
class Var:
    name: str

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple


@dataclass(frozen=True)
class Index:
    base: object
    args: tuple


@dataclass(frozen=True)
class Neg:
    x: object


@dataclass(frozen=True)
class Bin:
    op: str
    left: object
    right: object


@dataclass(frozen=True)
class Sum:
    items: tuple  # ((знак '+'|'-', вузол), ...)


@dataclass(frozen=True)
class Prod:
    items: tuple  # ((операція '*'|'/', вузол), ...)


Node = Num | Var | Call | Index | Neg | Bin | Sum | Prod


def is_terminating(q: int) -> bool:
    """Чи має дріб зі знаменником q скінченний десятковий запис."""
    for p in (2, 5):
        while q % p == 0:
            q //= p
    return q == 1


def fmt_number(v: Fraction) -> str:
    if v.denominator == 1:
        return str(v.numerator)
    if is_terminating(v.denominator):
        with localcontext() as ctx:
            ctx.prec = 60
            s = format(Decimal(v.numerator) / Decimal(v.denominator), "f")
        return s.rstrip("0").rstrip(".")
    return f"{v.numerator}/{v.denominator}"


# структура

def children(n) -> list:
    match n:
        case Bin(_, l, r):
            return [l, r]
        case Neg(x):
            return [x]
        case Call(_, args):
            return list(args)
        case Index(base, args):
            return [base, *args]
        case Sum(items) | Prod(items):
            return [t for _, t in items]
    return []


def is_leaf(n) -> bool:
    return not children(n)


def label(n) -> str:
    """Підпис вузла в дереві: операція або ім'я операнда."""
    match n:
        case Bin(op, _, _):
            return op
        case Neg():
            return "neg"
        case Call(name, args):
            return name if args else f"{name}()"
        case Index():
            return "[]"
        case Sum():
            return "Σ"
        case Prod():
            return "Π"
    return str(n)


def height(n) -> int:
    """Номер ярусу вузла: листки — 0, операція — 1 + максимум серед дітей."""
    ch = children(n)
    return 1 + max(height(c) for c in ch) if ch else 0


def count_ops(n) -> int:
    ch = children(n)
    return (1 if ch else 0) + sum(count_ops(c) for c in ch)


def variables(n) -> set[str]:
    if isinstance(n, Var):
        return {n.name}
    out = set()
    for c in children(n):
        out |= variables(c)
    return out


def is_constant(n) -> bool:
    """Вираз без змінних, функцій та індексів."""
    if isinstance(n, (Var, Call, Index)):
        return False
    return all(is_constant(c) for c in children(n))


# друк

ATOM = 5


def prec(n) -> int:
    match n:
        case Sum() | Bin("+" | "-", _, _):
            return 1
        case Prod() | Bin("*" | "/" | "%" | "//", _, _):
            return 2
        case Neg():
            return 3
        case Bin("^", _, _):
            return 4
        case Num(v) if v < 0:
            return 3
    return ATOM


def to_str(n, full: bool = False) -> str:
    """Текст виразу. full=True — кожна операція (крім кореня) береться в дужки,
    що показує структуру паралельного дерева."""
    return _str(n, full, root=True)


def _wrap(n, full: bool, need: bool) -> str:
    s = _str(n, full, root=False)
    if need or (full and prec(n) < ATOM):
        return f"({s})"
    return s


def _str(n, full: bool, root: bool) -> str:
    match n:
        case Num() | Var():
            return str(n)
        case Call(name, args):
            return f"{name}({', '.join(to_str(a, full) for a in args)})"
        case Index(base, args):
            return f"{_wrap(base, full, prec(base) < ATOM)}[{', '.join(to_str(a, full) for a in args)}]"
        case Neg(x):
            return "-" + _wrap(x, full, prec(x) <= 3)
        case Bin(op, l, r):
            p = prec(n)
            if op == "^":
                lw, rw = prec(l) <= p, prec(r) < p
            else:
                lw = prec(l) < p
                rw = prec(r) <= p if op in ("-", "/", "%", "//") else prec(r) < p
            sep = op if op in ("*", "/", "^") else f" {op} "
            return f"{_wrap(l, full, lw)}{sep}{_wrap(r, full, rw)}"
        case Sum(items):
            parts = []
            for k, (s, t) in enumerate(items):
                body = _wrap(t, full, prec(t) <= (1 if s == "-" else 0) or isinstance(t, Neg))
                parts.append(("-" if s == "-" else "") + body if k == 0 else f" {s} {body}")
            return "".join(parts)
        case Prod(items):
            parts = []
            for k, (o, t) in enumerate(items):
                body = _wrap(t, full, prec(t) <= 2 if o == "/" else prec(t) < 2 or isinstance(t, Neg))
                if k == 0:
                    parts.append(body if o == "*" else f"1/{body}")
                else:
                    parts.append(f"{o}{body}")
            return "".join(parts)
    raise TypeError(n)
