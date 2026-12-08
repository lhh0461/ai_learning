"""工具注册机制：@tool 装饰器自动生成 JSON Schema 并登记。

新增工具不需要改这个文件，直接在 tools/ 下新建模块写 @tool 函数即可。
"""

import inspect
from collections.abc import Callable
from types import UnionType
from typing import Annotated, Literal, Union, cast, get_args, get_origin, get_type_hints

from openai.types.chat import ChatCompletionToolParam

# 下面两个容器由 @tool 在导入时自动填充
tools_schema: list[ChatCompletionToolParam] = []
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {}

# Python 类型 → JSON Schema 类型
_JSON_TYPES: dict[object, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _annotation_to_schema(annotation: object) -> dict[str, object]:
    """把 Python 类型注解翻译成 JSON Schema 片段。"""
    if annotation is inspect.Parameter.empty:
        raise TypeError("工具参数缺少类型注解，无法生成 schema")

    origin = get_origin(annotation)
    args = get_args(annotation)

    # Annotated[T, "说明"] → T 的 schema + 参数描述
    if origin is Annotated:
        base, *metadata = args
        schema = _annotation_to_schema(base)
        for item in metadata:
            if isinstance(item, str):
                schema["description"] = item
                break
        return schema

    # Optional[T] / T | None：去掉 None，按 T 处理
    if origin in (Union, UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_schema(non_none[0])
        raise TypeError(f"暂不支持联合类型：{annotation}")

    # Literal["a", "b"] → 枚举
    if origin is Literal:
        return {"enum": list(args)}

    # list[T] → 数组
    if origin is list:
        item_type = args[0] if args else str
        return {"type": "array", "items": _annotation_to_schema(item_type)}

    # dict[...] → 对象
    if origin is dict:
        return {"type": "object"}

    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}

    raise TypeError(
        f"不支持的类型注解：{annotation}"
        "（可用：str / int / float / bool / list[T] / dict / Literal[...]）"
    )


def tool(fn: Callable[..., str]) -> Callable[..., str]:
    """装饰器：读函数签名、类型注解和 docstring，自动生成 schema 并注册。

    用法：

        from .registry import tool

        @tool
        def get_weather(city: str) -> str:
            '''查询指定城市的天气。当用户问到天气时使用。'''
            return ...

    docstring 会作为工具描述发给模型；参数是否有默认值决定它是否必填。
    """
    hints = get_type_hints(fn, include_extras=True)  # include_extras：保留 Annotated 里的描述
    parameters = inspect.signature(fn).parameters

    properties: dict[str, object] = {}
    required: list[str] = []
    for param_name, param in parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"工具 {fn.__name__} 不支持 *args / **kwargs 参数")

        param_schema = _annotation_to_schema(hints.get(param_name, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
        else:
            param_schema["default"] = param.default
        properties[param_name] = param_schema

    tools_schema.append(cast(ChatCompletionToolParam, {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": inspect.getdoc(fn) or fn.__name__,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }))
    TOOL_FUNCTIONS[fn.__name__] = fn
    return fn
