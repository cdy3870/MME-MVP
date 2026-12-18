"""The expression language of a rule's ``when`` (MME, MOD-137).

A condition is a Python-like expression over symptom names and numbers:

    preemptions > 0 or kv_cache_max >= 0.9
    waiting_max > 0 and kv_cache_max < 0.7
    itl_p99_ms > 2 * itl_p50_ms

Allowed: numbers, names (symptoms, facts, and in guards and gains ``new_value`` and
``old_value``), + - * /, comparisons (< <= > >= == !=, chained), ``and``, ``or``, ``not``,
``min(...)``, ``max(...)`` and parentheses. Nothing else is evaluated (no other calls,
attributes or subscripts), so a rulebook can't run code.

A symptom that wasn't measured raises ``MissingSymptom``: the rule's state is *unknown*,
which the planner reports instead of treating it as false.
"""

from __future__ import annotations

import ast
import operator
from typing import Mapping

_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


FUNCTIONS = {"min": min, "max": max}


class MissingSymptom(KeyError):
    """A condition needs a symptom the trial didn't measure."""


def parse(expression: str) -> ast.Expression:
    """Parse and validate a condition; ValueError names what isn't allowed."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid condition {expression!r}: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS) or node.keywords or not node.args:
                raise ValueError(f"Only {sorted(FUNCTIONS)} can be called, with arguments, in {expression!r}")
            continue
        allowed = (
            ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
            ast.BinOp, ast.Compare, ast.Name, ast.Load, ast.Constant,
            *_ARITHMETIC, *_COMPARE,
        )
        if not isinstance(node, allowed):
            raise ValueError(f"Unsupported construct {type(node).__name__} in {expression!r}")
        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool) or not isinstance(node.value, (int, float))
        ):
            raise ValueError(f"Only numbers are allowed as constants in {expression!r}")
    return tree


def names(expression: str) -> list[str]:
    """Names (symptoms, facts, candidate values) an expression uses, in reading order."""
    tree = parse(expression)
    functions = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in functions]
    out: list[str] = []
    for node in sorted(found, key=lambda n: (n.lineno, n.col_offset)):
        if node.id not in out:
            out.append(node.id)
    return out


def evaluate(expression: str, values: Mapping[str, float]) -> bool:
    """True when the condition holds; MissingSymptom when a needed value is absent."""
    return bool(value(expression, values))


def value(expression: str, values: Mapping[str, float]) -> float:
    """The expression's value (a gain); MissingSymptom when a needed value is absent."""

    def _eval(node: ast.AST):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values or values[node.id] is None:
                raise MissingSymptom(node.id)
            return float(values[node.id])
        if isinstance(node, ast.BoolOp):
            results = (_eval(v) for v in node.values)
            return all(results) if isinstance(node.op, ast.And) else any(results)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return not _eval(node.operand)
            return _ARITHMETIC[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp):
            return _ARITHMETIC[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Call):
            return FUNCTIONS[node.func.id](*(_eval(a) for a in node.args))
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, right_node in zip(node.ops, node.comparators):
                right = _eval(right_node)
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        raise ValueError(f"Unsupported construct {type(node).__name__}")

    return _eval(parse(expression))
