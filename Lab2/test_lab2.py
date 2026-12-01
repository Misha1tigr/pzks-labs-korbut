import math
import random
import unittest
from fractions import Fraction

from expr_ast import height, to_str, variables
from expr_parser import ParseError, parse
from main import TESTS, process
from parallel import build, constant_value, equivalent, lower_bound
from transform import normalize, simplify
from tree_view import level_rows

CASES = {name: expr for name, expr, _ in TESTS}


def tree_of(expr: str):
    return build(normalize(parse(expr)))


class MemoTests(unittest.TestCase):
    def test_heights(self):
        expected = {"М1": 3, "М2": 3, "М3": 3, "М4": 5, "P1": 3, "P2": 3,
                    "E1": 3, "E2": 4, "E3": 3, "Приклад": 4}
        for name, h in expected.items():
            with self.subTest(name):
                self.assertEqual(height(process(CASES[name]).tree), h)

    def test_all_equivalent(self):
        for name, expr, _ in TESTS:
            res = process(expr)
            if res.tree is not None:
                with self.subTest(name):
                    self.assertTrue(res.equivalent)
                    self.assertNotEqual(res.simplified_equivalent, False)

    def test_opening_brackets(self):
        self.assertEqual(to_str(normalize(parse(CASES["P1"]))), "a + b + c + d + e + f + g + h")
        self.assertEqual(to_str(normalize(parse(CASES["P2"]))), "a - b + c + d + e - f + g - h")

    def test_subtraction_and_division(self):
        self.assertEqual(to_str(tree_of("k-x-d-e"), full=True), "(k - x) - (d + e)")
        self.assertEqual(to_str(tree_of("f/g/h/q"), full=True), "(f/g)/(h*q)")

    def test_values(self):
        for name, value in (("E1", Fraction(1, 8)), ("E2", -35), ("E3", 39)):
            with self.subTest(name):
                self.assertEqual(constant_value(process(CASES[name]).tree), value)

    def test_simplification(self):
        self.assertEqual(to_str(process(CASES["S1"]).simplified), "i - 0.4 + e/2")

    def test_division_by_zero(self):
        res = process(CASES["S2"])
        self.assertEqual(len(res.math_errors), 3)
        self.assertIsNone(res.tree)

    def test_level_table_like_memo(self):
        rows = level_rows(tree_of("a+b*c"))
        self.assertEqual(rows, [["a", "b", "c"], ["a", "*", "*"], ["+", "+", "+"]])


class ParserTests(unittest.TestCase):
    def test_priorities(self):
        self.assertEqual(to_str(parse("-a^2*3+b"), full=True), "((-(a^2))*3) + b")
        self.assertEqual(to_str(parse("2x^2")), "2*x^2")

    def test_unsupported(self):
        with self.assertRaises(ParseError):
            parse("a & b")

    def test_lab1_errors_stop_processing(self):
        res = process("a + * b")
        self.assertIsNotNone(res.syntax_report)
        self.assertIsNone(res.tree)


class RandomTests(unittest.TestCase):
    """Випадкові вирази: дерево еквівалентне вихідному і не вище за нього."""

    def gen(self, rng: random.Random, depth: int) -> str:
        if depth == 0 or rng.random() < 0.25:
            return rng.choice("abcdefgh") if rng.random() < 0.8 else str(rng.randint(1, 9))
        if rng.random() < 0.1:
            return f"(-({self.gen(rng, depth - 1)}))"
        if rng.random() < 0.15:
            return f"({self.gen(rng, depth - 1)})"
        return f"{self.gen(rng, depth - 1)}{rng.choice('+-*/')}{self.gen(rng, depth - 1)}"

    def test_random(self):
        rng = random.Random(7)
        for _ in range(400):
            expr = self.gen(rng, 5)
            source = parse(expr)
            tree = build(normalize(source))
            with self.subTest(expr):
                self.assertNotEqual(equivalent(source, tree, variables(source)), False)
                self.assertLessEqual(height(tree), height(source))
                simplified, errors = simplify(normalize(source))
                if not errors:
                    self.assertNotEqual(equivalent(source, simplified, variables(source)), False)

    def test_flat_sum_is_optimal(self):
        for n in range(1, 40):
            expr = "-".join(f"x{k}" for k in range(n))
            self.assertEqual(height(tree_of(expr)), math.ceil(math.log2(n)) if n > 1 else 0)

    def test_kraft_bound(self):
        tree = tree_of(CASES["Приклад"])
        self.assertEqual(height(tree), lower_bound([0, 1, 0, 0, 0, 0, 2]))


if __name__ == "__main__":
    unittest.main()
