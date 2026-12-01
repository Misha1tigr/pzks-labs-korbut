"""Варіанти дерева паралельної форми однієї аналітичної форми: перегрупування елементів n-арних
сум і добутків за комутативним та асоціативним законами.

У нормалізованій формі ЛР2 сума — це список доданків зі знаками Σ(±t1, ±t2, …), добуток — список
множників з операціями Π(*f1, /f2, …). ЛР2 будує з такого списку бінарне дерево мінімальної висоти,
зберігаючи порядок елементів. Але елементи можна переставляти (комутативний закон) і групувати
по-різному (асоціативний закон): a + b + c + d = (a + b) + (c + d) = ((a + b) + c) + d = (a + c) + (b + d).
Значення виразу від цього не змінюється, а для матричної системи змінюються ярусні ширини, типи операцій
на ярусах і пересилання між ПЕ, тобто час виконання.

«Форма групи» (shape) — бінарне дерево над номерами елементів групи: номер — лист, пара — операція,
наприклад ((0, 2), (1, 3)). Варіант дерева задається словником {шлях до групи: форма групи};
групи, яких у словнику немає, будуються, як у ЛР2. Знаки та операції вузлів визначаються правилами
злиття ЛР2: (+a) і (−b) дають a − b, (−a) і (−b) — (a + b) зі знаком «−», (/a) і (/b) — (a·b) як дільник.
"""
from __future__ import annotations

from fractions import Fraction

from factoring import child_list
from lab2_bridge import (PROD_RULES, SUM_RULES, Bin, Call, Index, Neg, Num, Prod, Sum, Var, build, build_sum,
                         combine, height, negate)

MIN_ITEMS = 3          # перегрупування має сенс лише для груп з ≥ 3 елементів


# групи виразу

def groups(node, path=()) -> list[tuple[tuple, object]]:
    """Усі суми та добутки з ≥ 3 елементами разом зі шляхом до них (шлях — номери дочірніх
    вузлів, як у factoring.child_list)."""
    out = []
    if isinstance(node, (Sum, Prod)) and len(node.items) >= MIN_ITEMS:
        out.append((path, node))
    for k, child in enumerate(child_list(node)):
        out += groups(child, path + (k,))
    return out


def node_at(node, path: tuple):
    for k in path:
        node = child_list(node)[k]
    return node


# побудова дерева варіанта

def assemble(shape, items: list, rules: dict):
    """Форма групи + побудовані елементи (знак, піддерево) -> (знак, бінарне дерево)."""
    if isinstance(shape, int):
        return items[shape]
    (sl, left), (sr, right) = assemble(shape[0], items, rules), assemble(shape[1], items, rules)
    sign, op, swap = rules[sl, sr]
    if swap:
        left, right = right, left
    return sign, Bin(op, left, right)


def build_variant(node, shapes: dict, path=()):
    """Дерево паралельної форми, у якому групи зі словника shapes мають задану форму."""
    if not any(p[:len(path)] == path for p in shapes):
        return build(node)                                   # далі все як у ЛР2
    match node:
        case Sum(items) | Prod(items):
            built = [(s, build_variant(t, shapes, path + (k,))) for k, (s, t) in enumerate(items)]
            rules = SUM_RULES if isinstance(node, Sum) else PROD_RULES
            if path not in shapes:
                if isinstance(node, Sum):
                    return build_sum(built)
                op, tree = combine(built, rules)
                return Bin("/", Num(Fraction(1)), tree) if op == "/" else tree
            sign, tree = assemble(shapes[path], built, rules)
            if isinstance(node, Prod):
                return Bin("/", Num(Fraction(1)), tree) if sign == "/" else tree
            if sign == "+":
                return tree
            # усі доданки від'ємні: мінус ставиться над сумою або над одним доданком (як у ЛР2)
            options = [negate(tree)]
            for i, (_, t) in enumerate(built):
                variant = built[:i] + [("+", negate(t))] + built[i + 1:]
                options.append(assemble(shapes[path], variant, rules)[1])
            return min(options, key=height)
        case Bin(op, l, r):
            return Bin(op, build_variant(l, shapes, path + (0,)), build_variant(r, shapes, path + (1,)))
        case Neg(x):
            return Neg(build_variant(x, shapes, path + (0,)))
        case Call(name, args):
            return Call(name, tuple(build_variant(a, shapes, path + (k,)) for k, a in enumerate(args)))
        case Index(base, args):
            return Index(build_variant(base, shapes, path + (0,)),
                         tuple(build_variant(a, shapes, path + (k + 1,)) for k, a in enumerate(args)))
    return node


def fresh(n):
    """Копія дерева без спільних вузлів. Через кешування побудови однакові піддерева є одним
    об'єктом, а модель ЛР5 і рисунок ЛР2 розрізняють вузли за id, тому їх треба розділити."""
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


# форми груп

def leaves(shape) -> list[int]:
    return [shape] if isinstance(shape, int) else leaves(shape[0]) + leaves(shape[1])


def canonical(shape):
    """Порядок двох операндів однієї операції на значення і тип операції не впливає
    (правила злиття ЛР2 самі ставлять зменшуване ліворуч), тому форми порівнюються без нього."""
    if isinstance(shape, int):
        return shape
    a, b = canonical(shape[0]), canonical(shape[1])
    return (a, b) if min(leaves(a)) < min(leaves(b)) else (b, a)


def lab2_shape(items: list):
    """Форма групи, яку будує ЛР2: порядок елементів зберігається, розбиття відрізка — динамічним
    програмуванням за мінімумом висоти, за рівності — найбільш збалансоване (копія parallel.combine)."""
    n = len(items)
    h = [height(t) for _, t in items]
    best = {(i, i): (h[i], 0, -1) for i in range(n)}
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best[i, j] = min((max(best[i, k][0], best[k + 1, j][0]) + 1, abs((k - i + 1) - (j - k)), -k)
                             for k in range(i, j))

    def make(i, j):
        if i == j:
            return i
        k = -best[i, j][2]
        return make(i, k), make(k + 1, j)

    return make(0, n - 1)


def balanced(indices: list[int]):
    if len(indices) == 1:
        return indices[0]
    mid = (len(indices) + 1) // 2
    return balanced(indices[:mid]), balanced(indices[mid:])


def chain(indices: list[int]):
    shape = indices[0]
    for i in indices[1:]:
        shape = (shape, i)
    return shape


def ready_time(tree, duration) -> int:
    """Критичний шлях піддерева в тактах (час готовності результату на необмеженій кількості ПЕ)."""
    match tree:
        case Bin(op, l, r):
            return duration(op) + max(ready_time(l, duration), ready_time(r, duration))
        case Neg(x):
            return duration("neg") + ready_time(x, duration)
        case Call(name, args):
            return duration(name) + max((ready_time(a, duration) for a in args), default=0)
        case Index(base, args):
            return duration("[]") + max(ready_time(a, duration) for a in (base, *args))
    return 0


def greedy_shape(items: list, rules: dict, duration):
    """Форма з мінімальним критичним шляхом у тактах (жадібно, як алгоритм Хаффмана): щоразу
    об'єднуються два елементи, результат яких буде готовий найраніше. ЛР2 мінімізує висоту в ярусах,
    а тут враховується різний час операцій (* — 2 такти, / — 4)."""
    nodes = [(sign, ready_time(t, duration), k) for k, (sign, t) in enumerate(items)]
    while len(nodes) > 1:
        best = None
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                (si, ri, a), (sj, rj, b) = nodes[i], nodes[j]
                sign, op, _ = rules[si, sj]
                key = (max(ri, rj) + duration(op), duration(op), i, j)
                if best is None or key < best[0]:
                    best = (key, i, j, sign)
        (t, _, _, _), i, j, sign = best
        node = (sign, t, (nodes[i][2], nodes[j][2]))
        nodes = [x for k, x in enumerate(nodes) if k not in (i, j)] + [node]
    return nodes[0][2]


def sign_shape(items: list, rules: dict, duration):
    """Групування за знаком: спершу окремо об'єднуються всі доданки «+» і всі доданки «−»
    (для добутку — множники і дільники), а потім ці дві частини — однією операцією.
    Так на нижніх ярусах стоять однотипні операції, що вигідно для ОКМД-системи."""
    first = items[0][0]
    pos = [k for k, (s, _) in enumerate(items) if s == first]
    neg = [k for k, (s, _) in enumerate(items) if s != first]
    parts = []
    for part in (pos, neg):
        if part:
            sub = [items[k] for k in part]
            local = greedy_shape(sub, rules, duration)
            parts.append(relabel(local, part))
    return parts[0] if len(parts) == 1 else (parts[0], parts[1])


def chains_shape(items: list, rules: dict, duration, processors: int):
    """Ланцюжки по ПЕ: елементи розподіляються на P частин (за часом готовності, по черзі),
    кожна частина обчислюється ланцюжком в одному ПЕ без пересилань, і лише P часткових
    результатів збираються разом. Дерево вище, ніж у ЛР2, але пересилань між ПЕ менше."""
    order = sorted(range(len(items)), key=lambda k: (-ready_time(items[k][1], duration), k))
    p = max(1, min(processors, len(items) // 2))
    bins = [order[k::p] for k in range(p)]
    parts = [chain(sorted(b, key=lambda k: (ready_time(items[k][1], duration), k))) for b in bins if b]
    shape = parts[0]
    while len(parts) > 1:
        parts = [balanced_pair(parts[k:k + 2]) for k in range(0, len(parts), 2)]
        shape = parts[0]
    return shape


def balanced_pair(parts):
    return parts[0] if len(parts) == 1 else (parts[0], parts[1])


def relabel(shape, mapping: list[int]):
    if isinstance(shape, int):
        return mapping[shape]
    return relabel(shape[0], mapping), relabel(shape[1], mapping)


# кроки пошуку

def get(shape, pos: tuple):
    for k in pos:
        shape = shape[k]
    return shape


def put(shape, pos: tuple, new):
    if not pos:
        return new
    k = pos[0]
    return (put(shape[0], pos[1:], new), shape[1]) if k == 0 else (shape[0], put(shape[1], pos[1:], new))


def inner_positions(shape, pos=()):
    if isinstance(shape, int):
        return []
    return [pos] + inner_positions(shape[0], pos + (0,)) + inner_positions(shape[1], pos + (1,))


def moves(shape) -> list[tuple[str, object]]:
    """Сусідні форми групи: обмін двох елементів місцями (комутативний закон) та поворот
    вузла (A∘B)∘C ↔ A∘(B∘C) (асоціативний закон). Разом вони дають будь-яку форму групи."""
    out, seen = [], {canonical(shape)}

    def add(kind, new):
        c = canonical(new)
        if c not in seen:
            seen.add(c)
            out.append((kind, c))

    ls = sorted(leaves(shape))
    for a in range(len(ls)):
        for b in range(a + 1, len(ls)):
            i, j = ls[a], ls[b]
            add(("swap", i, j), relabel(shape, [j if x == i else i if x == j else x for x in range(max(ls) + 1)]))
    for pos in inner_positions(shape):
        x = get(shape, pos)
        if not isinstance(x[1], int):          # A∘(B∘C) -> (A∘B)∘C та (A∘C)∘B
            a, (b, c) = x[0], x[1]
            add(("rot", pos), put(shape, pos, ((a, b), c)))
            add(("rot", pos), put(shape, pos, ((a, c), b)))
        if not isinstance(x[0], int):          # (A∘B)∘C -> A∘(B∘C) та B∘(A∘C)
            (a, b), c = x[0], x[1]
            add(("rot", pos), put(shape, pos, (a, (b, c))))
            add(("rot", pos), put(shape, pos, (b, (a, c))))
    return out


def count_shapes(n: int) -> int:
    """Кількість різних форм групи з n елементів: (2n − 3)!! = 1·3·5·…·(2n − 3)."""
    out = 1
    for k in range(3, 2 * n - 2, 2):
        out *= k
    return out
