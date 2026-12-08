import json
import logging
import os
import time
from typing import cast

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
)

# 工具全部来自 tools/ 包：导入时自动执行各模块里的 @tool 完成注册；
# 新增工具只需在 tools/ 下新建一个模块，不用改本文件。
from tools import TOOL_FUNCTIONS, tools_schema

# 从项目根目录的 .env 读取凭据（不存在时静默跳过，使用系统环境变量）
load_dotenv()


def _require_env(name: str) -> str:
    """读取必需的环境变量；缺失时给出明确提示，而不是带着空 key 去请求。"""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"缺少环境变量 {name}。请在项目根目录的 .env 文件中配置（参考 .env.example），"
            "或通过系统环境变量设置。"
        )
    return value


# ============================================================
# 1. 初始化客户端（以 DeepSeek / OpenAI 兼容接口为例）
# ============================================================
client = OpenAI(
    api_key=_require_env("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
)
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
MAX_STEPS = 10  # 循环护栏：最多让模型思考 10 轮
SYSTEM_PROMPT = "你是一个有精神分裂，一会冷酷的不怎么理人，一会热情如火的助手"


# ============================================================
# 1.5 日志：只记录关键流程（每轮问模型 → 工具调用 → 工具结果）
# ============================================================
LOG_TO_FILE = False           # True：同时写日志文件，便于事后逐轮复盘
LOG_FILE = "agent_trace.log"  # 仅 LOG_TO_FILE=True 时生效

LOG_FORMAT = "%(asctime)s | %(levelname)-5s | %(message)s"
LOG_DATEFMT = "%H:%M:%S"

logger = logging.getLogger("agent")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:  # 防止重复执行时重复添加 handler
    _console_handler = logging.StreamHandler()
    _console_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATEFMT))
    logger.addHandler(_console_handler)
    if LOG_TO_FILE:
        _file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        _file_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATEFMT))
        logger.addHandler(_file_handler)


# ---------- 日志辅助函数 ----------
def _short(text: str | None, limit: int = 200) -> str:
    """把多行内容压成一行并截断，避免日志刷屏。"""
    text = " ".join(str("" if text is None else text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def _log_usage(response: ChatCompletion) -> None:
    """记录本轮 token 用量，方便估算成本。"""
    usage = getattr(response, "usage", None)
    if usage is None:
        logger.info("    token 用量：接口未返回 usage")
        return
    logger.info(
        "    token 用量：prompt=%s / completion=%s / total=%s",
        getattr(usage, "prompt_tokens", "?"),
        getattr(usage, "completion_tokens", "?"),
        getattr(usage, "total_tokens", "?"),
    )


# ============================================================
# 2. Agent Loop：整个 Agent 的心脏
# ============================================================
def agent_loop(
    user_message: str,
    messages: list[ChatCompletionMessageParam] | None = None,
) -> tuple[str, list[ChatCompletionMessageParam]]:
    """在给定对话历史上跑完一轮 Agent Loop。

    返回 (最终回答, messages)；messages 由调用方保存并传给下一轮，实现多轮对话。
    """
    if messages is None:
        messages = []
    # system 消息只在历史里没有时插入一次，避免多轮对话越积越多
    if not any(isinstance(m, dict) and m.get("role") == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": user_message})

    logger.info("=" * 78)
    logger.info("用户输入：%s", user_message)
    logger.info(
        "模型=%s | 最大轮数=%d | 可用工具=%s",
        MODEL,
        MAX_STEPS,
        ", ".join(TOOL_FUNCTIONS),
    )

    for step in range(1, MAX_STEPS + 1):
        logger.info("-" * 78)
        logger.info(
            "[第 %d/%d 轮] ① 问模型（messages 共 %d 条）",
            step, MAX_STEPS, len(messages),
        )

        # ---- 2.1 问模型：下一步做什么？----
        started_at = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",  # 让模型自己决定是否调用工具
            extra_body={"thinking": {"type": "disabled"}},
        )
        elapsed_ms = (time.perf_counter() - started_at) * 1000

        assistant_msg = response.choices[0].message
        logger.info(
            "[第 %d/%d 轮] ② 模型输出（%.0f ms）：%s",
            step, MAX_STEPS, elapsed_ms,
            _short(assistant_msg.content) or "（无文本）",
        )
        _log_usage(response)
        for tool_call in assistant_msg.tool_calls or []:
            logger.info(
                "    请求工具 %s(%s)",
                tool_call.function.name, _short(tool_call.function.arguments, 120),
            )

        # ---- 2.2 如果模型没有请求工具调用 → 循环结束 ----
        if not assistant_msg.tool_calls:
            final_answer = assistant_msg.content or "（模型没有返回内容）"
            logger.info(
                "[第 %d/%d 轮] ③ 没有工具调用 → 循环结束，上面就是最终回答",
                step, MAX_STEPS,
            )
            logger.info("=" * 78)
            return final_answer, messages

        # ---- 2.3 模型请求了工具调用：先把这条 assistant 消息追加进历史 ----
        # 它是 SDK 返回的 pydantic 对象，发送时会被自动序列化；
        # 但它不在 ChatCompletionMessageParam（TypedDict 联合）里，cast 只为让类型检查放行。
        messages.append(cast(ChatCompletionMessageParam, assistant_msg))

        # ---- 2.4 逐个执行模型点名的工具，把结果回填 ----
        for call_index, tool_call in enumerate(assistant_msg.tool_calls, 1):
            fn_name = tool_call.function.name
            raw_args = tool_call.function.arguments

            logger.info(
                "[第 %d/%d 轮] ③ 执行工具 #%d：%s(%s)",
                step, MAX_STEPS, call_index, fn_name, _short(raw_args, 120),
            )

            tool_started_at = time.perf_counter()
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                tool_result = f"参数解析失败：{raw_args}"
                logger.warning("        参数不是合法 JSON：%s", exc)
            else:
                fn = TOOL_FUNCTIONS.get(fn_name)
                if fn is None:
                    tool_result = f"未知工具：{fn_name}"
                    logger.warning(
                        "        工具表中没有该工具，可用工具：%s",
                        ", ".join(TOOL_FUNCTIONS),
                    )
                else:
                    try:
                        tool_result = fn(**args)
                    except Exception as e:
                        tool_result = f"工具执行异常：{e}"
                        logger.exception("        工具执行异常")

            tool_elapsed_ms = (time.perf_counter() - tool_started_at) * 1000
            logger.info("    工具返回（%.1f ms）：%s", tool_elapsed_ms, _short(tool_result))

            # 关键一步：把工具结果作为 role="tool" 的消息塞回去
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            })

        # 循环继续：带着工具结果，再次去问模型

    logger.warning("已达到最大步数 %d，任务未完成。", MAX_STEPS)
    logger.info("=" * 78)
    return f"已达到最大步数 {MAX_STEPS}，任务未完成。", messages


# ============================================================
# 3. 交互式运行：每敲一行回车发给模型，模型答完继续等下一行
# ============================================================
def main() -> None:
    messages: list[ChatCompletionMessageParam] = []  # 整个会话共享的对话历史
    print("输入内容后按回车发送；输入 exit 退出。")

    while True:
        try:
            user_input = input("\n请输入> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("再见。")
            break

        snapshot = len(messages)
        try:
            answer, messages = agent_loop(user_input, messages)
        except KeyboardInterrupt:
            del messages[snapshot:]  # 中断时丢弃这一轮未完成的记录
            print("\n已中断本轮，回到输入。")
            continue

        print(f"\n助手> {answer}")


if __name__ == "__main__":
    main()
