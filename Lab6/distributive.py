"""Дистрибутивний закон: розкриття дужок  a(b + c) = ab + ac.

Вираз береться в нормалізованій формі ЛР2: сума — це список доданків зі знаками
Σ(±t1, ±t2, …), добуток — список множників з операціями Π(*f1, /f2, …).
Дужки з + та - (a - (b - c)) ЛР2 вже розкриває при нормалізації, тому тут розкриваються
лише дужки, що стоять у добутку. Один крок перетворення:
  1) у деякому добутку вибирається множник-сума S (дужка) та непорожня множина R інших
     множників цього добутку;
  2) дужка S множиться на всі множники з R: кожен доданок S множиться (ділиться) на них,
     а якщо в R є інша дужка, дужки перемножуються «кожен доданок на кожен»;
  3) S і множники з R замінюються однією дужкою з результатом. Якщо R — це всі інші
     множники, дужка зникає: її доданки стають доданками зовнішньої суми.
Дужки, перед якими стоїть «/», як чисельник не розкриваються: (a + b)/(c + d) можна розкрити
лише як a/(c + d) + b/(c + d). Але в знаменнику кілька дільників перемножуються:
x/(a + b)/e = x/((a + b)*e) = x/(a*e + b*e) — це крок «розкриття в знаменнику».
"""
from __future__ import annotations

from itertools import combinations

from factoring import FLIP, Move, child_list, factor_text, flatten, is_one, replace
from lab2_bridge import Prod, Sum, make_prod, make_sum, prod_items, to_str

ALL_SUBSETS_UP_TO = 4   # якщо в добутку ≤ 4 інших множників, перебираються всі їхні підмножини


def is_bracket(node) -> bool:
    """Дужка — сума з ≥ 2 доданків."""
    return isinstance(node, Sum) and len(node.items) > 1


def prods_with_paths(n, path=()):
    """Усі добутки виразу разом зі шляхом до них (у дужках, аргументах функцій, знаменниках)."""
    if isinstance(n, Prod):
        yield path, n
    for k, child in enumerate(child_list(n)):
        yield from prods_with_paths(child, path + (k,))


def subsets(indices: list[int]) -> list[tuple[int, ...]]:
    """Непорожні множини множників, на які множиться дужка. Якщо множників багато,
    беруться лише окремі множники та всі разом."""
    if len(indices) <= ALL_SUBSETS_UP_TO:
        return [c for r in range(1, len(indices) + 1) for c in combinations(indices, r)]
    return [(i,) for i in indices] + [tuple(indices)]


def term_factors(node) -> list[tuple[str, object]]:
    """Доданок дужки як список множників: a*b/c -> [*a, *b, /c], 2 -> [*2]."""
    return prod_items(node, "*")


def multiply(factors: list[tuple[str, object]]) -> list[tuple[str, list]]:
    """Перемножує множники (у заданому порядку) з розкриттям дужок.
    Повертає список доданків (знак, множники)."""
    terms = [("+", [])]
    for op, f in factors:
        if op == "*" and is_bracket(f):
            terms = [(sign if s == "+" else FLIP[sign], facs + term_factors(t))
                     for sign, facs in terms for s, t in f.items]
        else:
            terms = [(sign, facs + [(op, f)]) for sign, facs in terms]
    return terms


def make_term(factors: list[tuple[str, object]]):
    """Добуток без одиничних множників: 1*d -> d, -1 -> 1."""
    return make_prod([(o, f) for o, f in factors if not is_one(o, f)])


def expand(factors: list[tuple[str, object]]):
    """Розкриває добуток множників у суму."""
    return make_sum([(sign, make_term(facs)) for sign, facs in multiply(factors)])


def numerator_moves(items: tuple):
    """Розкриття дужки-множника: S*R -> (S·R розкрито)."""
    for i, (op, s) in enumerate(items):
        if op != "*" or not is_bracket(s):
            continue
        others = [j for j, (o, f) in enumerate(items) if j != i and not is_one(o, f)]
        for chosen in subsets(others):
            group = sorted((i, *chosen))
            new = expand([items[j] for j in group])
            new_items = [("*", new) if j == i else items[j] for j in range(len(items)) if j == i or j not in chosen]
            label = "·".join(factor_text(*items[j]) for j in chosen)
            yield group, label, new_items, new


def denominator_moves(items: tuple):
    """Розкриття дужки в знаменнику: x/S/R = x/(S·R розкрито)."""
    divisors = [j for j, (o, _) in enumerate(items) if o == "/"]
    for i in divisors:
        if not is_bracket(items[i][1]):
            continue
        others = [j for j in divisors if j != i]
        for chosen in subsets(others):
            group = sorted((i, *chosen))
            new = expand([("*", items[j][1]) for j in group])
            new_items = [("/", new) if j == i else items[j] for j in range(len(items)) if j == i or j not in chosen]
            label = "÷" + "·".join(factor_text("*", items[j][1]) for j in chosen)
            yield group, label, new_items, ("/", new)


def moves(root) -> list[Move]:
    """Усі можливі кроки розкриття дужок в усіх добутках виразу."""
    out = []
    for path, p in prods_with_paths(root):
        before = to_str(p)
        for gen in (numerator_moves, denominator_moves):
            for group, label, new_items, new in gen(p.items):
                new_prod = make_prod(new_items)
                after = to_str(new_prod)
                result = flatten(replace(root, path, new_prod))
                out.append(Move(path, tuple(group), [label], before, after, result, law="D"))
    return out

