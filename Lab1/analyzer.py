from enum import Enum, auto

from lexer import ExprError, Kind, Lexer, Token


class State(Enum):
    START = auto()
    NUMBER = auto()
    IDENT = auto()
    UNARY = auto()        # після унарного + - !
    BINARY = auto()       # після бінарного оператора
    PREFIX = auto()       # після префіксного ++ --
    POSTFIX = auto()      # після постфіксного ++ --
    GROUP_OPEN = auto()   # ( як групування
    CALL_OPEN = auto()    # ( виклику функції
    INDEX_OPEN = auto()   # [
    CLOSE = auto()        # )
    INDEX_CLOSE = auto()  # ]
    COMMA = auto()
    END = auto()


# Звідси може початися операнд
OPERAND = {Kind.NUMBER: State.NUMBER, Kind.STRING: State.NUMBER,
           Kind.IDENT: State.IDENT, Kind.LPAREN: State.GROUP_OPEN}
# Початок (під)виразу: додатково дозволені унарні оператори
SUBEXPR_START = OPERAND | {Kind.ADD: State.UNARY, Kind.NOT: State.UNARY,
                           Kind.INC: State.PREFIX}
# Після завершеного операнда
AFTER_VALUE = {Kind.ADD: State.BINARY, Kind.BINOP: State.BINARY,
               Kind.RPAREN: State.CLOSE, Kind.RBRACKET: State.INDEX_CLOSE,
               Kind.COMMA: State.COMMA, Kind.EOF: State.END}

TRANSITIONS: dict[State, dict[Kind, State]] = {
    State.START: SUBEXPR_START,
    State.GROUP_OPEN: SUBEXPR_START,
    State.INDEX_OPEN: SUBEXPR_START,
    State.COMMA: SUBEXPR_START,
    State.CALL_OPEN: SUBEXPR_START | {Kind.RPAREN: State.CLOSE},
    State.UNARY: OPERAND,
    State.BINARY: OPERAND,
    State.PREFIX: {Kind.IDENT: State.IDENT},
    # NUMBER -> IDENT: неявне множення 2x (лише без пробілу між ними)
    State.NUMBER: AFTER_VALUE | {Kind.IDENT: State.IDENT},
    State.IDENT: AFTER_VALUE | {Kind.LPAREN: State.CALL_OPEN,
                                Kind.LBRACKET: State.INDEX_OPEN,
                                Kind.INC: State.POSTFIX},
    State.INDEX_CLOSE: AFTER_VALUE | {Kind.LBRACKET: State.INDEX_OPEN,
                                      Kind.INC: State.POSTFIX},
    State.CLOSE: AFTER_VALUE,
    State.POSTFIX: AFTER_VALUE,
}

VALUE_STATES = {State.NUMBER, State.IDENT, State.CLOSE, State.INDEX_CLOSE, State.POSTFIX}
OPEN_STATES = {State.GROUP_OPEN, State.CALL_OPEN, State.INDEX_OPEN}
PAIRS = {")": "(", "]": "["}


class ExprAnalyzer:
    """Синтаксичний аналізатор: кінцевий автомат + стек дужок."""

    def __init__(self, text: str):
        self.text = text
        self.state = State.START
        self.prev: Token | None = None
        self.stack: list[tuple[Token, State]] = []
        self.errors: list[ExprError] = []
        self.after_unknown = False

    def analyze(self) -> list[ExprError]:
        tokens, lex_errors = Lexer(self.text).tokenize()
        self.errors.extend(lex_errors)
        for tok in tokens:
            if tok.kind is Kind.UNKNOWN:
                self.after_unknown = True  # вже повідомлено лексером
                continue
            self._step(tok)
            self.after_unknown = False
        for tok, _ in self.stack:
            self._error(tok, f"Відкриваюча дужка '{tok.text}' не має парної закриваючої")
        self.errors.sort(key=lambda e: e.pos)
        return self.errors

    def _step(self, tok: Token):
        if tok.kind in (Kind.RPAREN, Kind.RBRACKET) and not self._close_bracket(tok):
            return  # зайва дужка: пропускаємо, стан не змінюється
        if tok.kind is Kind.COMMA and not self._comma_allowed():
            self._error(tok, "Кома поза списком аргументів функції чи індексу")
            self._move(tok, State.COMMA)
            return

        allowed = TRANSITIONS[self.state]
        nxt = allowed.get(tok.kind)
        if nxt is State.IDENT and self.state is State.NUMBER and self.prev.end != tok.pos:
            nxt = None  # "2 x" — пропущено оператор
        if nxt is None:
            nxt = self._recover_state(tok)
            # Невідомий символ між операндами, найімовірніше, був оператором —
            # не дублюємо помилку "пропущено оператор"
            if not (self.after_unknown and self.state in VALUE_STATES and
                    nxt in (State.NUMBER, State.IDENT, State.GROUP_OPEN, State.UNARY)):
                self._error(tok, self._describe(tok))
        if nxt in OPEN_STATES:
            self.stack.append((tok, nxt))
        self._move(tok, nxt)

    def _move(self, tok: Token, state: State):
        self.prev, self.state = tok, state

    def _error(self, tok: Token, message: str):
        self.errors.append(ExprError(tok.pos, max(len(tok.text), 1), message))

    def _close_bracket(self, tok: Token) -> bool:
        want = PAIRS[tok.text]
        if not any(t.text == want for t, _ in self.stack):
            self._error(tok, f"Закриваюча дужка '{tok.text}' не має парної відкриваючої")
            return False
        while self.stack[-1][0].text != want:
            t, _ = self.stack.pop()
            self._error(t, f"Дужку '{t.text}' не закрито до '{tok.text}' на позиції {tok.pos}")
        self.stack.pop()
        return True

    def _comma_allowed(self) -> bool:
        return bool(self.stack) and self.stack[-1][1] in (State.CALL_OPEN, State.INDEX_OPEN)

    def _recover_state(self, tok: Token) -> State:
        """Стан, у який переходимо після помилки: вважаємо, що токен
        стоїть на своєму місці, і продовжуємо аналіз з нього."""
        expecting_value = self.state not in VALUE_STATES
        return {
            Kind.NUMBER: State.NUMBER, Kind.STRING: State.NUMBER,
            Kind.IDENT: State.IDENT, Kind.NOT: State.UNARY,
            Kind.ADD: State.UNARY if expecting_value else State.BINARY,
            Kind.BINOP: State.BINARY,
            Kind.INC: State.PREFIX if expecting_value else State.POSTFIX,
            Kind.LPAREN: State.GROUP_OPEN, Kind.LBRACKET: State.INDEX_OPEN,
            Kind.RPAREN: State.CLOSE, Kind.RBRACKET: State.INDEX_CLOSE,
            Kind.COMMA: State.COMMA, Kind.EOF: State.END,
        }[tok.kind]

    def _describe(self, tok: Token) -> str:
        s, p, t = self.state, self.prev, tok.text
        operators = (Kind.ADD, Kind.BINOP, Kind.NOT, Kind.INC)

        if s is State.START:
            return "Порожній вираз" if tok.kind is Kind.EOF else f"Вираз не може починатися з '{t}'"
        if tok.kind is Kind.EOF:
            return f"Неочікуваний кінець виразу після '{p.text}'"
        if s is State.PREFIX:
            return f"Після '{p.text}' очікується змінна, знайдено '{t}'"

        if s in VALUE_STATES:
            if tok.kind is Kind.INC:
                return f"'{t}' можна застосувати лише до змінної, а не до '{p.text}'"
            if tok.kind is Kind.LBRACKET:
                return f"Індексування '[' можна застосувати лише до змінної, а не до '{p.text}'"
            if s is State.NUMBER and tok.kind is Kind.LPAREN:
                return f"Константа '{p.text}' не може бути ім'ям функції"
            if s is State.CLOSE and tok.kind is Kind.LPAREN:
                return "Пропущено оператор між дужками ')('"
            return f"Пропущено оператор між '{p.text}' та '{t}'"

        # Далі — стани, що очікують операнд
        if tok.kind in operators:
            if s in (State.UNARY, State.BINARY):
                return f"Подвійна операція: '{t}' після '{p.text}'"
            return f"Оператор '{t}' не може стояти після '{p.text}'"
        if s is State.GROUP_OPEN and tok.kind is Kind.RPAREN:
            return "Порожні дужки '()'"
        if s is State.INDEX_OPEN and tok.kind is Kind.RBRACKET:
            return "Порожній індекс '[]'"
        if s in (State.CALL_OPEN, State.COMMA) and tok.kind in (Kind.COMMA, Kind.RPAREN, Kind.RBRACKET):
            return f"Пропущено аргумент, знайдено '{t}'"
        if tok.kind is Kind.LBRACKET:
            return "Індексування '[' можна застосувати лише до змінної"
        return f"Пропущено операнд після '{p.text}', знайдено '{t}'"


def analyze(text: str) -> list[ExprError]:
    return ExprAnalyzer(text).analyze()
