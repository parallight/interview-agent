"""工具的基本形态：名字 + 说明 + 参数 schema + 一个 Python 函数 + 权限。

模型只看得见 name / description / parameters（见 Tool.schema），看不见你的 Python。
所以 description 要写清楚「什么时候调用、什么时候不要调用」。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolContext:
    """工具执行时能拿到的东西：本次会话的记忆、LLM、和一些开关。"""

    memory: Any  # interviewer.memory.Memory
    llm: Any = None  # interviewer.llm.LLM
    confirmed: set = field(default_factory=set)  # 用户已确认过的「需要确认」的工具名
    is_owner: bool = True  # 是不是这份数据的主人（分享链接的访客不是面试官主人的数据主人）


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict, ToolContext], Any]
    scope: str = "read"  # read | write
    owner_only: bool = False  # 只能读写自己的数据
    confirm: bool = False  # 有副作用：执行前要用户确认
    number: str = ""  # 工具编号 ①–⑥

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


class ToolError(Exception):
    """工具执行失败。错误文字会原样返回给模型，让它改参数重试。"""


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def validate_args(schema: dict, args: Any) -> list[str]:
    """一个够用的 JSON Schema 校验：必填、类型、枚举。返回错误列表（中文，给模型看）。"""
    if not isinstance(args, dict):
        return ["参数必须是一个 JSON 对象"]
    errors = []
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args or args[key] in (None, ""):
            errors.append(f"缺少必填参数 `{key}`")
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            errors.append(f"未知参数 `{key}`（可用参数：{', '.join(props) or '无'}）")
            continue
        typ = spec.get("type")
        py = _TYPES.get(typ)
        if py and value is not None:
            ok = isinstance(value, py) and not (typ in ("integer", "number") and isinstance(value, bool))
            if not ok:
                errors.append(f"参数 `{key}` 应为 {typ}，收到 {type(value).__name__}")
                continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"参数 `{key}` 只能是 {spec['enum']} 之一，收到 {value!r}")
    return errors


def to_text(result: Any, limit: int = 4000) -> str:
    """工具结果放回上下文前统一转成文字，并截断——上下文是一份预算。"""
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    if len(text) > limit:
        text = text[:limit] + f"…（已截断，原长 {len(text)} 字符）"
    return text
