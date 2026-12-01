"""Побудова дерева виразу за токенами лексера ЛР1 (метод рекурсивного спуску).

Пріоритети (від найнижчого):
  <вираз>   ::= <терм> { ("+" | "-") <терм> }
  <терм>    ::= <унарний> { ("*" | "/" | "%" | "//") <унарний> | <унарний без пробілу після числа> }
  <унарний> ::= ("+" | "-") <унарний> | <степінь>
  <степінь> ::= <первинний> [ ("^" | "**") <унарний> ]      ; правоасоціативний
  <первинний> ::= <число> | <змінна> | <ідент> "(" [<аргументи>] ")"
                | <ідент> "[" <аргументи> "]" { "[" <аргументи> "]" } | "(" <вираз> ")"
"""
from fractions import Fraction

from expr_ast import Bin, Call, Index, Neg, Num, Var
from lab1_bridge import Kind, Lexer, Token

UNSUPPORTED = {Kind.NOT: "логічне заперечення", Kind.INC: "інкремент/декремент",
               Kind.STRING: "рядковий літерал", Kind.UNKNOWN: "невідомий символ"}
MUL_OPS = ("*", "/", "%", "//")
POW_OPS = ("^", "**")


class ParseError(Exception):
    def __init__(self, pos: int, message: str):
        super().__init__(f"{message} на позиції {pos}")
        self.pos = pos
        self.message = message


def parse_number(text: str) -> Fraction:
    if text[:2].lower() in ("0x", "0b"):
        return Fraction(int(text, 0))
    if text.startswith("."):
        text = "0" + text
    if text.endswith("."):
        text += "0"
    return Fraction(text)


class Parser:
    def __init__(self, text: str):
        self.tokens, _ = Lexer(text).tokenize()
        self.i = 0
        self.prev: Token | None = None

    def parse(self):
        self._check_supported()
        node = self._expr()
        if self._peek().kind is not Kind.EOF:
            t = self._peek()
            raise ParseError(t.pos, f"Неочікуваний токен '{t.text}'")
        return node

    # ------------------------------------------------------------ службові
    def _check_supported(self):
        for t in self.tokens:
            what = UNSUPPORTED.get(t.kind)
            if t.kind is Kind.BINOP and t.text in ("&", "|"):
                what = "логічний оператор"
            if what:
                raise ParseError(t.pos, f"Операція '{t.text}' ({what}) не підтримується при розпаралелюванні")

    def _peek(self) -> Token:
        return self.tokens[self.i]

    def _next(self) -> Token:
        self.prev = self.tokens[self.i]
        self.i += 1
        return self.prev

    def _expect(self, kind: Kind, text: str):
        t = self._next()
        if t.kind is not kind:
            raise ParseError(t.pos, f"Очікувалось '{text}', знайдено '{t.text}'")

    # ------------------------------------------------------------ граматика
    def _expr(self):
        node = self._term()
        while self._peek().kind is Kind.ADD:
            op = self._next().text
            node = Bin(op, node, self._term())
        return node

    def _term(self):
        node = self._unary()
        while True:
            t = self._peek()
            if t.kind is Kind.BINOP and t.text in MUL_OPS:
                self._next()
                node = Bin(t.text, node, self._unary())
            elif t.kind is Kind.IDENT and self.prev.kind is Kind.NUMBER and self.prev.end == t.pos:
                node = Bin("*", node, self._unary())  # неявне множення 2x
            else:
                return node

    def _unary(self):
        if self._peek().kind is Kind.ADD:
            op = self._next().text
            x = self._unary()
            return Neg(x) if op == "-" else x
        return self._power()

    def _power(self):
        base = self._primary()
        t = self._peek()
        if t.kind is Kind.BINOP and t.text in POW_OPS:
            self._next()
            return Bin("^", base, self._unary())
        return base

    def _primary(self):
        t = self._next()
        if t.kind is Kind.NUMBER:
            return Num(parse_number(t.text), t.text)
        if t.kind is Kind.LPAREN:
            node = self._expr()
            self._expect(Kind.RPAREN, ")")
            return node
        if t.kind is Kind.IDENT:
            if self._peek().kind is Kind.LPAREN:
                self._next()
                return Call(t.text, self._args(Kind.RPAREN, ")"))
            node = Var(t.text)
            while self._peek().kind is Kind.LBRACKET:
                self._next()
                node = Index(node, self._args(Kind.RBRACKET, "]"))
            return node
        raise ParseError(t.pos, f"Очікувався операнд, знайдено '{t.text or 'кінець виразу'}'")

    def _args(self, close: Kind, close_text: str) -> tuple:
        args = []
        if self._peek().kind is not close:
            args.append(self._expr())
            while self._peek().kind is Kind.COMMA:
                self._next()
                args.append(self._expr())
        self._expect(close, close_text)
        return tuple(args)


def parse(text: str):
    return Parser(text).parse()
