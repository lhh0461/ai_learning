"""工具包。

导入本包时会自动扫描目录下的所有模块，执行其中的 @tool 装饰器完成注册。
新增工具：在本目录新建 xxx.py，写一个带类型注解和 docstring 的函数挂上 @tool 即可，
不需要修改 sample.py 或本文件。
"""

import pkgutil
from importlib import import_module

from .registry import TOOL_FUNCTIONS, tools_schema, tool

# 自动导入本目录下的所有工具模块（文件名以 _ 开头的除外），触发 @tool 注册
for _module in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if _module.name.startswith("_") or _module.name == "registry":
        continue
    import_module(f"{__name__}.{_module.name}")

__all__ = ["TOOL_FUNCTIONS", "tools_schema", "tool"]
