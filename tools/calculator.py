"""安全计算器工具：用 ast 解析表达式，避免直接 eval 带来的风险。"""

import ast
import operator
from typing import Annotated

from .registry import tool

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("只支持数字常量")
    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("不支持的运算符")
        return op(_eval_node(node.left), _eval_node(node.right))
    raise ValueError("表达式中包含不允许的内容")


@tool
def calculate(expression: Annotated[str, "合法的数学表达式，例如：128*96 + 45**2"]) -> str:
    """计算数学表达式。当用户需要精确计算时使用。"""
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
        return str(result)
    except Exception as e:
        return f"计算失败：{e}"
