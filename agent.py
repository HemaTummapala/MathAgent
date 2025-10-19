from __future__ import annotations
import math
import re
from typing import Any, Dict, List, Tuple

Number = float | int

# ------------------ Math Tools ------------------ #
def add(nums: List[Number]) -> float:
    return sum(float(n) for n in nums)

def subtract(nums: List[Number]) -> float:
    nums = list(nums)
    if not nums:
        raise ValueError("subtract requires at least one operand")
    out = float(nums[0])
    for n in nums[1:]:
        out -= float(n)
    return out

def multiply(nums: List[Number]) -> float:
    result = 1.0
    for n in nums:
        result *= float(n)
    return result

def divide(nums: List[Number]) -> float:
    nums = list(nums)
    if not nums:
        raise ValueError("divide requires at least one operand")
    result = float(nums[0])
    for n in nums[1:]:
        d = float(n)
        if d == 0:
            raise ZeroDivisionError("division by zero")
        result /= d
    return result

def power(base: Number, exp: Number) -> float:
    return float(base) ** float(exp)

def mod(a: Number, b: Number) -> float:
    b = float(b)
    if b == 0:
        raise ZeroDivisionError("modulo by zero")
    return float(a) % b

def factorial(n: Number) -> float:
    n = int(n)
    if n < 0:
        raise ValueError("factorial undefined for negative numbers")
    return float(math.factorial(n))

# ------------------ Tool Registry (LLM-Ready) ------------------ #
class Tool:
    def __init__(self, name: str, description: str, parameters: Dict[str, Any], handler):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler

    def schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def __call__(self, args: Dict[str, Any]) -> Any:
        return self.handler(args)

TOOLS = {
    "add": Tool(
        "add", "Add a list of numbers.",
        {"type": "object", "properties": {"nums": {"type": "array", "items": {"type": "number"}}}, "required": ["nums"]},
        lambda args: add(args["nums"]),
    ),
    "subtract": Tool(
        "subtract", "Subtract numbers left to right.",
        {"type": "object", "properties": {"nums": {"type": "array", "items": {"type": "number"}}}, "required": ["nums"]},
        lambda args: subtract(args["nums"]),
    ),
    "multiply": Tool(
        "multiply", "Multiply a list of numbers.",
        {"type": "object", "properties": {"nums": {"type": "array", "items": {"type": "number"}}}, "required": ["nums"]},
        lambda args: multiply(args["nums"]),
    ),
    "divide": Tool(
        "divide", "Divide numbers left to right (no zeros in divisors).",
        {"type": "object", "properties": {"nums": {"type": "array", "items": {"type": "number"}}}, "required": ["nums"]},
        lambda args: divide(args["nums"]),
    ),
    "power": Tool(
        "power", "Compute base ** exp.",
        {"type": "object", "properties": {"base": {"type": "number"}, "exp": {"type": "number"}}, "required": ["base", "exp"]},
        lambda args: power(args["base"], args["exp"]),
    ),
    "mod": Tool(
        "mod", "Compute a % b.",
        {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]},
        lambda args: mod(args["a"], args["b"]),
    ),
    "factorial": Tool(
        "factorial", "Compute n! for non-negative integer n.",
        {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        lambda args: factorial(args["n"]),
    ),
}

# ------------------ Expression Evaluator (safe) ------------------ #
_NUM = re.compile(r"^\d*\.?\d+$")
_TOKEN = re.compile(r"(?x)(\d*\.?\d+|[+\-*/^%()])")

def _is_num(t: str) -> bool:
    return bool(_NUM.fullmatch(t))

def tokenize(expr: str) -> List[str]:
    expr = expr.replace(" ", "")
    return _TOKEN.findall(expr)

def to_rpn(tokens: List[str]) -> List[str]:
    """Convert infix tokens to RPN using shunting-yard algorithm with unary +/-."""
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2, "^": 3}
    right_assoc = {"^"}
    out, stack = [], []
    prev = None

    for t in tokens:
        if _is_num(t):
            out.append(t)
        elif t in ("+", "-"):
            # handle unary +/- by inserting a leading 0
            if prev is None or (prev in prec) or prev == "(":
                out.append("0")
            while stack and stack[-1] in prec and (
                (prec[stack[-1]] > prec[t]) or
                (prec[stack[-1]] == prec[t] and t not in right_assoc)
            ):
                out.append(stack.pop())
            stack.append(t)
        elif t in ("*", "/", "%", "^"):
            while stack and stack[-1] in prec and (
                (prec[stack[-1]] > prec[t]) or
                (prec[stack[-1]] == prec[t] and t not in right_assoc)
            ):
                out.append(stack.pop())
            stack.append(t)
        elif t == "(":
            stack.append(t)
        elif t == ")":
            while stack and stack[-1] != "(":
                out.append(stack.pop())
            if not stack:
                raise ValueError("Mismatched parentheses")
            stack.pop()
        else:
            raise ValueError(f"Unknown token: {t}")
        prev = t

    while stack:
        op = stack.pop()
        if op in ("(", ")"):
            raise ValueError("Mismatched parentheses")
        out.append(op)
    return out

def eval_rpn(rpn: List[str]) -> float:
    ops = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "/": lambda a, b: a / b,
        "%": lambda a, b: a % b,
        "^": lambda a, b: a ** b,
    }
    st: List[float] = []
    for t in rpn:
        if _is_num(t):
            st.append(float(t))
        else:
            if len(st) < 2:
                raise ValueError("Invalid expression")
            b = st.pop()
            a = st.pop()
            if t == "/" and b == 0.0:
                raise ZeroDivisionError("division by zero")
            if t == "%" and b == 0.0:
                raise ZeroDivisionError("modulo by zero")
            st.append(ops[t](a, b))
    if len(st) != 1:
        raise ValueError("Invalid expression")
    return st[0]

# ------------------ Expression Agent ------------------ #
class MathAgent:
    """Agent that parses and evaluates math expressions (no structured mode)."""

    def route(self, expression: str) -> Tuple[List[str], float]:
        expression = expression.strip()
        if not expression:
            raise ValueError("Empty input")

        plan: List[str] = [f"Expression: {expression}"]
        tokens = tokenize(expression)
        plan.append(f"Tokens: {tokens}")
        rpn = to_rpn(tokens)
        plan.append(f"RPN: {rpn}")
        result = eval_rpn(rpn)
        plan.append(f"Evaluated to {result}")
        return plan, result

    @staticmethod
    def tool_schemas() -> List[Dict[str, Any]]:
        return [t.schema() for t in TOOLS.values()]
