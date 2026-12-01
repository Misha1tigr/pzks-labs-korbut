"""Підключення модулів лабораторної роботи №2 (а через неї — і ЛР1).

ЛР2 дає: лексичну та синтаксичну перевірку ЛР1, розбір виразу в дерево, нормалізацію
(n-арні суми Σ та добутки Π), пошук ділення на 0 та побудову дерева паралельної форми
мінімальної висоти. Саме це дерево є вхідними даними для моделі паралельної системи ЛР5.
"""
import sys
from pathlib import Path

LAB2_DIR = Path(__file__).resolve().parent.parent / "Lab2"
if str(LAB2_DIR) not in sys.path:
    sys.path.append(str(LAB2_DIR))

from expr_ast import (Bin, Call, Index, Neg, Num, Var, children, count_ops, height, label,  # noqa: E402
                      to_str, variables)
from expr_parser import ParseError, parse  # noqa: E402
from lab1_bridge import check_syntax  # noqa: E402
from parallel import build, equivalent, evaluate, stats  # noqa: E402
from transform import normalize, simplify  # noqa: E402
from tree_view import ascii_tree, level_table, save_image  # noqa: E402

__all__ = ["Bin", "Call", "Index", "Neg", "Num", "Var", "children", "count_ops", "height", "label", "to_str",
           "variables", "ParseError", "parse", "check_syntax", "build", "equivalent", "evaluate", "stats",
           "normalize", "simplify", "ascii_tree", "level_table", "save_image"]
