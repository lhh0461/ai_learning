"""天气工具（示例数据）。"""

from typing import Annotated

from .registry import tool


@tool
def get_weather(city: Annotated[str, "城市名称，例如：北京、上海"]) -> str:
    """查询指定城市的天气。当用户问到天气时使用。"""
    mock_data = {"北京": "晴，12°C", "上海": "多云，18°C", "广州": "小雨，22°C"}
    return mock_data.get(city, f"暂时没有「{city}」的天气数据。")
