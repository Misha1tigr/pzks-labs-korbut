"""Асоціативний закон: винесення спільного множника за дужки  ab + ac = a(b + c).
Модуль перенесено з ЛР3; у ЛР4 він потрібен для комбінованого пошуку (розкриття + винесення),
а також дає спільні функції обходу та перебудови дерева (canon, child_list, replace, flatten).

Вираз береться в нормалізованій формі ЛР2: сума — це список доданків зі знаками
Σ(±t1, ±t2, …), добуток — список множників з операціями Π(*f1, /f2, …).
Один крок перетворення:
  1) у деякій сумі вибирається група з ≥ 2 доданків, що мають спільний множник;
  2) з групи виноситься їхня спільна частина (усі спільні множники та дільники);
  3) група замінюється одним доданком «спільна частина × (сума решт)».
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from lab2_bridge import (Bin, Call, Index, Neg, Num, Prod, Sum, Var, fmt_number, make_prod, make_sum,
                         prod_items, split_sign, sum_items, to_str)

FLIP = {"+": "-", "-": "+"}
ALL_SUBSETS_UP_TO = 5   # якщо множник мають ≤ 5 доданків, перебираються всі їхні підмножини


# ------------------------------------------------------------ канонічний запис

def canon(n) -> str:
    """Запис виразу, що не залежить від порядку доданків і множників.
    Потрібен, щоб упізнавати однакові множники (b - 2 і -2 + b) та однакові форми."""
    match n:
        case Num(v):
            return fmt_number(v)
        case Var(name):
            return name
        case Call(name, args):
            return f"{name}({','.join(canon(a) for a in args)})"
        case Index(base, args):
            return f"{canon(base)}[{','.join(canon(a) for a in args)}]"
        case Neg(x):
            return f"-({canon(x)})"
        case Bin(op, l, r):
            return f"({canon(l)}{op}{canon(r)})"
        case Sum(items):
            return "S(" + ",".join(sorted(s + canon(t) for s, t in items)) + ")"
        case Prod(items):
            return "P(" + ",".join(sorted(o + canon(t) for o, t in items if not is_one(o, t))) + ")"
    raise TypeError(n)


def is_one(op: str, node) -> bool:
    return op == "*" and isinstance(node, Num) and node.value == 1


def negated(s: Sum) -> Sum:
    return Sum(tuple((FLIP[sign], t) for sign, t in s.items))


def factor_key(op: str, node) -> tuple[str, bool]:
    """Ключ множника та ознака «записаний з протилежним знаком».
    Суми a - b і b - a мають один ключ: (b - a) = -(a - b), тому їх теж можна винести."""
    if isinstance(node, Sum) and len(node.items) > 1:
        pos, neg = canon(node), canon(negated(node))
        if neg < pos:
            return op + neg, True
        return op + pos, False
    return op + canon(node), False


# ------------------------------------------------------------ доданок суми

@dataclass
class Term:
    sign: str                         # знак доданка в сумі
    factors: list[tuple[str, object]]  # множники (операція, вузол) без одиничних
    keys: list[tuple[str, bool]]       # ключі множників (factor_key)


def decompose(sign: str, node) -> Term:
    if isinstance(node, Prod):
        factors = [(o, t) for o, t in node.items if not is_one(o, t)]
    else:
        factors = [("*", node)]
    return Term(sign, factors, [factor_key(o, t) for o, t in factors])


def factor_text(op: str, node) -> str:
    text = to_str(node)
    if isinstance(node, (Sum, Prod, Bin)) or text.startswith("-"):
        text = f"({text})"
    return text if op == "*" else "/" + text


# ------------------------------------------------------------ один крок

@dataclass
class Move:
    path: tuple            # шлях до суми, в якій виконується крок
    group: tuple[int, ...]  # номери доданків, з яких виноситься множник
    common: list[str]      # винесені множники (текст)
    before: str            # група доданків до перетворення
    after: str             # отриманий доданок
    result: object         # увесь вираз після кроку
    law: str = "A"         # закон: A — асоціативний (винесення), D — дистрибутивний (розкриття)

    @property
    def label(self) -> str:
        return "·".join(self.common)


def factor_group(items: tuple, terms: list[Term], group: tuple[int, ...]):
    """Виносить спільну частину групи доданків. Повертає (нові доданки суми, винесені множники,
    новий доданок)."""
    common = Counter(terms[group[0]].keys[k][0] for k in range(len(terms[group[0]].keys)))
    for i in group[1:]:
        common &= Counter(key for key, _ in terms[i].keys)
    if not common:
        return None

    inner, parity_first = [], None
    first_common_pos: set[int] = set()
    for i in group:
        t = terms[i]
        need = common.copy()
        rest, parity = [], False
        for pos, ((op, f), (key, flipped)) in enumerate(zip(t.factors, t.keys)):
            if need[key] > 0:
                need[key] -= 1
                parity ^= flipped
                if i == group[0]:
                    first_common_pos.add(pos)
            else:
                rest.append((op, f))
        if parity_first is None:
            parity_first = parity
        sign = t.sign if parity == parity_first else FLIP[t.sign]
        inner.append((sign, make_prod(rest)))

    outer = "+"
    if inner[0][0] == "-":  # мінус першого доданка виносимо разом із множником: -a*b - a*c = -a*(b + c)
        outer = "-"
        inner = [(FLIP[s], t) for s, t in inner]
    inner_sum = Sum(tuple(inner))

    # Спільні множники лишаються на своїх місцях у першому доданку групи, а дужка стає
    # на місце його першого «неспільного» множника: a*b + a*c -> a*(b + c), a*b + c*b -> (a + c)*b.
    first = terms[group[0]]
    mult_rest = [p for p, (op, _) in enumerate(first.factors) if p not in first_common_pos and op == "*"]
    if mult_rest:
        insert_at = mult_rest[0]
    else:
        mult_common = [p for p in first_common_pos if first.factors[p][0] == "*"]
        insert_at = max(mult_common) + 1 if mult_common else 0
    new_factors, taken = [], []
    for pos, (op, f) in enumerate(first.factors):
        if pos == insert_at:
            new_factors.append(("*", inner_sum))
        if pos in first_common_pos:
            new_factors.append((op, f))
            taken.append(factor_text(op, f))
    if insert_at >= len(first.factors):
        new_factors.append(("*", inner_sum))
    new_term = make_prod(new_factors)

    new_items = []
    for k, item in enumerate(items):
        if k == group[0]:
            new_items.append((outer, new_term))
        elif k not in group:
            new_items.append(item)
    return new_items, taken, (outer, new_term)


def candidate_groups(terms: list[Term]) -> list[tuple[int, ...]]:
    """Групи доданків, що мають спільний множник.
    Для множника, який мають m ≤ 5 доданків, перебираються всі підмножини з ≥ 2 доданків.
    Для частішого множника — уся множина T, а також T ∩ T' та T \\ T' для інших множників
    (так, наприклад, з групи «усі доданки з b» виділяються ті, що мають ще й f)."""
    index: dict[str, set[int]] = {}
    for i, t in enumerate(terms):
        for key, _ in t.keys:
            index.setdefault(key, set()).add(i)
    groups: set[tuple[int, ...]] = set()
    for key, idx in index.items():
        if len(idx) < 2:
            continue
        ordered = tuple(sorted(idx))
        if len(ordered) <= ALL_SUBSETS_UP_TO:
            for r in range(2, len(ordered) + 1):
                groups.update(combinations(ordered, r))
            continue
        groups.add(ordered)
        for other, idx2 in index.items():
            if other != key:
                for g in (idx & idx2, idx - idx2):
                    if len(g) >= 2:
                        groups.add(tuple(sorted(g)))
    return sorted(groups, key=lambda g: (g[0], -len(g), g))


# ------------------------------------------------------------ обхід дерева

def sums_with_paths(n, path=()):
    """Усі суми з ≥ 2 доданками (разом з вкладеними: у дужках, аргументах функцій, знаменниках)."""
    if isinstance(n, Sum) and len(n.items) > 1:
        yield path, n
    for k, child in enumerate(child_list(n)):
        yield from sums_with_paths(child, path + (k,))


def child_list(n) -> list:
    match n:
        case Sum(items) | Prod(items):
            return [t for _, t in items]
        case Bin(_, l, r):
            return [l, r]
        case Neg(x):
            return [x]
        case Call(_, args):
            return list(args)
        case Index(base, args):
            return [base, *args]
    return []


def replace(n, path: tuple, new):
    if not path:
        return new
    k, rest = path[0], path[1:]
    match n:
        case Sum(items):
            items = list(items)
            items[k] = (items[k][0], replace(items[k][1], rest, new))
            return Sum(tuple(items))
        case Prod(items):
            items = list(items)
            items[k] = (items[k][0], replace(items[k][1], rest, new))
            return Prod(tuple(items))
        case Bin(op, l, r):
            return Bin(op, replace(l, rest, new), r) if k == 0 else Bin(op, l, replace(r, rest, new))
        case Neg(x):
            return Neg(replace(x, rest, new))
        case Call(name, args):
            args = list(args)
            args[k] = replace(args[k], rest, new)
            return Call(name, tuple(args))
        case Index(base, args):
            if k == 0:
                return Index(replace(base, rest, new), args)
            args = list(args)
            args[k - 1] = replace(args[k - 1], rest, new)
            return Index(base, tuple(args))
    raise TypeError(n)


def flatten(n):
    """Повторна нормалізація після кроку: вкладені суми та добутки розкриваються
    (a*(b*(c + d)) -> a*b*(c + d)), знак множника переноситься на рівень суми."""
    match n:
        case Sum(items):
            out = []
            for s, t in items:
                out += sum_items(flatten(t), s)
            return make_sum(out)
        case Prod(items):
            negative, out = False, []
            for o, t in items:
                neg, f = split_sign(flatten(t))
                negative ^= neg
                out += prod_items(f, o)
            return make_prod(out, negative)
        case Bin(op, l, r):
            return Bin(op, flatten(l), flatten(r))
        case Neg(x):
            return Neg(flatten(x))
        case Call(name, args):
            return Call(name, tuple(flatten(a) for a in args))
        case Index(base, args):
            return Index(flatten(base), tuple(flatten(a) for a in args))
    return n


def moves(root) -> list[Move]:
    """Усі можливі кроки винесення спільного множника в усіх сумах виразу."""
    out = []
    for path, s in sums_with_paths(root):
        terms = [decompose(sign, t) for sign, t in s.items]
        for group in candidate_groups(terms):
            done = factor_group(s.items, terms, group)
            if done is None:
                continue
            new_items, taken, new_term = done
            before = to_str(make_sum([s.items[i] for i in group]))
            after = to_str(make_sum([new_term]))
            result = flatten(replace(root, path, make_sum(new_items)))
            out.append(Move(path, group, taken, before, after, result))
    return out
