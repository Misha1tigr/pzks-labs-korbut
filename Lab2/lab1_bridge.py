"""Підключення модулів лабораторної роботи №1 (лексер і синтаксичний аналізатор)."""
import sys
from pathlib import Path

LAB1_DIR = Path(__file__).resolve().parent.parent / "Lab1"
if str(LAB1_DIR) not in sys.path:
    sys.path.append(str(LAB1_DIR))

from analyzer import analyze as lab1_analyze  # noqa: E402
from lexer import Kind, Lexer, Token  # noqa: E402
from report import format_report as lab1_format_report  # noqa: E402

__all__ = ["Kind", "Lexer", "Token", "lab1_analyze", "lab1_format_report", "check_syntax"]


def check_syntax(text: str) -> str | None:
    """Повертає звіт ЛР1, якщо у виразі є лексичні чи синтаксичні помилки, інакше None."""
    errors = lab1_analyze(text)
    return lab1_format_report(text, errors) if errors else None
