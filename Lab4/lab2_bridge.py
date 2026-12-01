"""Підключення модулів лабораторної роботи №2 (а через неї — і ЛР1).

ЛР2 дає: лексичну та синтаксичну перевірку ЛР1, розбір виразу в дерево, нормалізацію
(n-арні суми Σ та добутки Π), спрощення з пошуком ділення на 0 та побудову дерева
паралельної форми мінімальної висоти.
"""
import functools
import sys
from pathlib import Path

LAB2_DIR = Path(__file__).resolve().parent.parent / "Lab2"
if str(LAB2_DIR) not in sys.path:
    sys.path.append(str(LAB2_DIR))

import parallel as _parallel  # noqa: E402
from expr_ast import (Bin, Call, Index, Neg, Num, Prod, Sum, Var, count_ops, fmt_number,  # noqa: E402
                      height, is_constant, to_str, variables)
from expr_parser import ParseError, parse  # noqa: E402
from lab1_bridge import check_syntax  # noqa: E402
from transform import make_prod, make_sum, normalize, prod_items, simplify, split_sign, sum_items  # noqa: E402
from tree_view import ascii_tree, level_table, save_image  # noqa: E402

# Вузли дерева незмінні (frozen dataclass), тому побудову паралельного дерева можна кешувати:
# різні еквівалентні форми мають багато спільних піддерев, і кожне з них будується лише раз.
_parallel.build = functools.lru_cache(maxsize=None)(_parallel.build)
build = _parallel.build
equivalent = _parallel.equivalent
stats = _parallel.stats
constant_value = _parallel.constant_value

__all__ = ["Bin", "Call", "Index", "Neg", "Num", "Prod", "Sum", "Var", "count_ops", "fmt_number", "height",
           "is_constant", "to_str", "variables", "ParseError", "parse", "check_syntax", "make_prod", "make_sum",
           "normalize", "prod_items", "simplify", "split_sign", "sum_items", "ascii_tree", "level_table",
           "save_image", "build", "equivalent", "stats", "constant_value"]
