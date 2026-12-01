import re
import string
from dataclasses import dataclass
from enum import Enum, auto


class Kind(Enum):
    NUMBER = auto()
    IDENT = auto()
    STRING = auto()
    ADD = auto()       # + -  (бінарні або унарні — залежно від контексту)
    BINOP = auto()     # * / // % ** ^ & |
    NOT = auto()       # !
    INC = auto()       # ++ --
    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COMMA = auto()
    UNKNOWN = auto()
    EOF = auto()


@dataclass
class Token:
    kind: Kind
    text: str
    pos: int

    @property
    def end(self) -> int:
        return self.pos + len(self.text)


@dataclass
class ExprError:
    pos: int
    length: int
    message: str


# Порядок важливий: довші оператори перевіряються першими (максимальне захоплення)
OPERATORS = [
    ("**", Kind.BINOP), ("//", Kind.BINOP), ("++", Kind.INC), ("--", Kind.INC),
    ("+", Kind.ADD), ("-", Kind.ADD), ("*", Kind.BINOP), ("/", Kind.BINOP),
    ("%", Kind.BINOP), ("^", Kind.BINOP), ("&", Kind.BINOP), ("|", Kind.BINOP),
    ("!", Kind.NOT),
]
PUNCTUATION = {"(": Kind.LPAREN, ")": Kind.RPAREN, "[": Kind.LBRACKET,
               "]": Kind.RBRACKET, ",": Kind.COMMA}

DIGITS = set(string.digits)
WORD_START = set(string.ascii_letters + "_")
WORD = WORD_START | DIGITS
WHITESPACE = set(" \t")
KNOWN = WORD | WHITESPACE | set("+-*/%^&|!()[],.\"")

HEX_RE = re.compile(r"0[xX][0-9a-fA-F]+")
BIN_RE = re.compile(r"0[bB][01]+")


class Lexer:
    def __init__(self, text: str):
        self.text = text
        self.i = 0
        self.tokens: list[Token] = []
        self.errors: list[ExprError] = []

    def tokenize(self) -> tuple[list[Token], list[ExprError]]:
        while self.i < len(self.text):
            c = self.text[self.i]
            if c in WHITESPACE:
                self.i += 1
            elif c in DIGITS or (c == "." and self._peek(1) in DIGITS):
                self._number()
            elif c in WORD_START:
                self._identifier()
            elif c == '"':
                self._string()
            elif c in PUNCTUATION:
                self._emit(PUNCTUATION[c], c)
            elif not self._operator():
                self._unknown()
        self.tokens.append(Token(Kind.EOF, "", len(self.text)))
        return self.tokens, self.errors

    def _peek(self, offset: int = 0) -> str:
        j = self.i + offset
        return self.text[j] if j < len(self.text) else ""

    def _emit(self, kind: Kind, text: str) -> Token:
        tok = Token(kind, text, self.i)
        self.tokens.append(tok)
        self.i += len(text)
        return tok

    def _error(self, tok: Token, message: str):
        self.errors.append(ExprError(tok.pos, len(tok.text), message))

    def _take_while(self, chars: set) -> str:
        j = self.i
        while j < len(self.text) and self.text[j] in chars:
            j += 1
        return self.text[self.i:j]

    def _number(self):
        prefix = self.text[self.i:self.i + 2].lower()
        if prefix in ("0x", "0b"):
            # Префіксна константа захоплює всі символи слова, щоб помилку
            # на кшталт 0x0R чи 0b20 було видно як одну некоректну константу
            tok = self._emit(Kind.NUMBER, self._take_while(WORD))
            pattern, name = (HEX_RE, "шістнадцяткова") if prefix == "0x" else (BIN_RE, "двійкова")
            if not pattern.fullmatch(tok.text):
                self._error(tok, f"Некоректна {name} константа '{tok.text}'")
            return
        tok = self._emit(Kind.NUMBER, self._take_while(DIGITS | {"."}))
        if tok.text.count(".") > 1:
            self._error(tok, f"Зайва десяткова крапка в числі '{tok.text}'")

    def _identifier(self):
        start = self.i
        j = self.i
        bad = False
        while True:
            while j < len(self.text) and self.text[j] in WORD:
                j += 1
            # Один невідомий символ всередині слова (var#4, b$c) — це зіпсований
            # ідентифікатор, а не окремий токен
            if self.text[j:j + 1] not in KNOWN and self.text[j + 1:j + 2] in WORD:
                bad, j = True, j + 1
            else:
                break
        tok = self._emit(Kind.IDENT, self.text[start:j])
        if bad:
            self._error(tok, f"Некоректний ідентифікатор '{tok.text}'")

    def _string(self):
        end = self.text.find('"', self.i + 1)
        if end == -1:
            tok = self._emit(Kind.STRING, self.text[self.i:])
            self._error(tok, "Незакритий рядковий літерал")
        else:
            tok = self._emit(Kind.STRING, self.text[self.i:end + 1])
            self._error(tok, f"Рядкові літерали не підтримуються: {tok.text}")

    def _operator(self) -> bool:
        for op, kind in OPERATORS:
            if self.text.startswith(op, self.i):
                self._emit(kind, op)
                return True
        return False

    def _unknown(self):
        text = self.text[self.i]
        while self._peek(len(text)) and self._peek(len(text)) not in KNOWN:
            text += self._peek(len(text))
        tok = self._emit(Kind.UNKNOWN, text)
        self._error(tok, f"Невідомий символ '{tok.text}'")
