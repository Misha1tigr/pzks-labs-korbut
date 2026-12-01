from lexer import ExprError

RED = "\033[91m"
RESET = "\033[0m"


def format_report(expr: str, errors: list[ExprError], color: bool = False) -> str:
    expr = expr.replace("\t", " ")  # таб займає одну позицію, як і в аналізаторі
    width = max(len(expr), max((e.pos + 1 for e in errors), default=0))

    tens = "".join(str(i // 10 % 10) if i % 10 == 0 and i else " " for i in range(width))
    units = "".join(str(i % 10) for i in range(width))

    marks = [" "] * width
    for e in errors:
        for i in range(e.pos, min(e.pos + e.length, width)):
            if marks[i] == " ":
                marks[i] = "~"
        marks[e.pos] = "^"

    shown = expr
    if color:
        shown = "".join(f"{RED}{c}{RESET}" if marks[i] != " " else c for i, c in enumerate(expr))

    lines = [f"        {tens.rstrip()}"] if width > 10 else []
    lines += [f"[pos]   {units}", f"[expr]  {shown}", f"[point] {''.join(marks).rstrip()}"]
    if not errors:
        lines.append("Помилок не знайдено")
    else:
        lines.append(f"Знайдено помилок: {len(errors)}")
        lines += [f"  {e.message} на позиції {e.pos}" for e in errors]
    return "\n".join(lines)
