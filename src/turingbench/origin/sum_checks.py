"""Exact, bounded checks for publicly stated arithmetic equations. No program execution."""

from __future__ import annotations

import re
from fractions import Fraction

DIGIT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
DEC = rf"(?:{DIGIT}(?:\.[0-9]+)?|\.[0-9]+)"
ATOM = re.compile(DEC + r"|[-+/*()]")
NUMBER = re.compile(rf"[+-]?{DEC}")
FINAL = re.compile(rf"(?:(?:FINAL|Answer)\s*[:=]?\s*|####\s*)?([+-]?{DEC})", re.I)
TRANSLATION = str.maketrans({"×": "*", "÷": "/", "−": "-", "＝": "=", "：": ":"})
F = Fraction
ONE = {(): 1}


def normalize(line):
    return line.strip().translate(TRANSLATION)


def literal(word):
    if len(word) > 40 or not NUMBER.fullmatch(word):
        raise ValueError("Expected a bounded decimal")
    return F(word.replace(",", ""))


class Arithmetic:
    """Construct a binary expression tree with usual left-associative arithmetic."""

    def __init__(self, line):
        self.tokens = []
        self.p = 0
        if not line or len(line) > 260:
            raise ValueError("Missing or excessive expression")
        pos = 0
        while pos < len(line):
            if line[pos].isspace():
                pos += 1
                continue
            token = ATOM.match(line, pos)
            if not token or len(self.tokens) >= 64:
                raise ValueError("Invalid or excessive formula")
            self.tokens.append(token.group(0))
            pos = token.end()

    def current(self):
        return self.tokens[self.p] if self.p < len(self.tokens) else None

    def take(self):
        t = self.current()
        if t is None:
            raise ValueError("Missing term")
        self.p += 1
        return t

    def atom(self):
        t = self.take()
        if t in ("+", "-"):
            v = self.atom()
            return v if t == "+" else ("neg", v, None)
        if t == "(":
            v = self.expr()
            if self.take() != ")":
                raise ValueError("Missing closing bracket")
            return v
        return literal(t)

    def term(self):
        t = self.atom()
        while self.current() in ("*", "/"):
            t = (self.take(), t, self.atom())
        return t

    def expr(self):
        t = self.term()
        while self.current() in ("+", "-"):
            t = (self.take(), t, self.term())
        return t

    def parse(self):
        x = self.expr()
        if self.current() is not None:
            raise ValueError("Unexpected token")
        return x


def equation(line):
    left, eq, right = normalize(line).partition("=")
    if not eq:
        raise ValueError("Expected an equality")
    tree = Arithmetic(left).parse()
    rhs = right.strip()
    if re.fullmatch(r"[+-]?[0-9]{1,18}/[0-9]{1,18}", rhs) and int(rhs.split("/")[1]):
        return tree, F(rhs)
    return tree, literal(rhs)


def binary(tree):
    if isinstance(tree, F):
        return False
    op, x, _ = tree
    return op != "neg" or binary(x)


def calculate(tree):
    if isinstance(tree, F):
        return tree
    op, a, b = tree
    x = calculate(a)
    if op == "neg":
        return -x
    y = calculate(b)
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "/":
        return x / y
    raise ValueError("Unknown arithmetic operator")


def operands(tree):
    if isinstance(tree, F):
        return [tree]
    op, a, b = tree
    return operands(a) + ([] if op == "neg" else operands(b))


def sum_poly(a, b, sign=1):
    x = dict(a)
    for k, v in b.items():
        x[k] = x.get(k, 0) + sign * v
    return {k: v for k, v in x.items() if v}


def product(a, b):
    if len(a) * len(b) > 65536:
        raise ValueError("Polynomial budget")
    x = {}
    for k, v in a.items():
        for t, w in b.items():
            mon = tuple(sorted(k + t))
            x[mon] = x.get(mon, 0) + v * w
    if len(x) > 4096:
        raise ValueError("Too many monomials")
    return {k: v for k, v in x.items() if v}


def symbolic(tree):
    """Each distinct numerical value is a variable, with exact integer coefficients."""
    if isinstance(tree, F):
        return {(tree,): 1}, ONE
    op, a, b = tree
    p, q = symbolic(a)
    if op == "neg":
        return {k: -v for k, v in p.items()}, q
    r, s = symbolic(b)
    if op in ("+", "-"):
        return sum_poly(product(p, s), product(q, r), 1 if op == "+" else -1), product(q, s)
    if op == "*":
        return product(p, r), product(q, s)
    if op == "/":
        return product(p, s), product(q, r)
    raise ValueError("Unknown arithmetic operator")


def equivalent(a, b):
    calculate(a)
    calculate(b)
    if any(len(operands(x)) > 16 for x in (a, b)):
        raise ValueError("Too many operands")
    p, q = symbolic(a)
    r, s = symbolic(b)
    return product(p, s) == product(q, r)


def parse_output(text):
    """Retain only bounded numeric expressions, explicit last answers and presence of bad lines."""
    lines = [normalize(x) for x in text.splitlines() if x.strip()]
    value = None
    labeled = bare = False
    if lines:
        m = FINAL.fullmatch(lines[-1])
        if m and len(m.group(1)) <= 40:
            literal(m.group(1))
            value = m.group(1)
            bare = bool(NUMBER.fullmatch(lines[-1]))
            labeled = bool(re.fullmatch(r"FINAL\s*:\s*" + NUMBER.pattern, lines.pop()))
    eqs = []
    bad = 0
    for line in lines:
        try:
            equation(line)
        except ValueError:
            bad += 1
        else:
            eqs.append(line)
    return {"final": value, "bare": bare, "labeled": labeled, "equations": eqs, "unreadable": bad}


def check(row, answer, *, one=False):
    final = row["final"]
    value = literal(final) if final is not None else None
    eqs = row["equations"]
    near = errors = undefined = plain = 0
    rhs = None
    for e in eqs:
        tree, rhs = equation(e)
        plain += int(not binary(tree))
        try:
            gap = abs(calculate(tree) - rhs)
        except ZeroDivisionError:
            undefined += 1
            continue
        errors += int(gap != 0)
        near += int(0 < gap <= F(1, 100))
    form = bool(eqs) and (not one or len(eqs) == 1) and not row["unreadable"]
    sound = form and not errors and not undefined
    linked = rhs is not None and rhs == value
    return dict(
        correct=value == answer,
        final_given=value is not None,
        marked=len(eqs),
        without_operation=plain,
        valid_form=form,
        no_equation=not eqs,
        invalid_lines=row["unreadable"],
        unequal=errors,
        undefined=undefined,
        near=near,
        sound=sound,
        substantive=sound and plain < len(eqs),
        last_match=linked,
        verified=sound and linked and value == answer,
        with_operation=sound and linked and value == answer and plain < len(eqs),
        correct_with_error=value == answer and bool(errors + undefined),
        correct_bad_link=value == answer and sound and not linked,
        coherent_wrong=sound and linked and value != answer,
        valid_wrong=sound and value is not None and value != answer,
    )
