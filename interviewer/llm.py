"""OpenAI 兼容的 LLM 客户端。

同一份代码可以连：
- 自己后训练的 Qwen（vLLM：OPENAI_BASE_URL=http://localhost:8000/v1，MODEL=interviewer-lora）
- 任意云端大模型网关（换 OPENAI_BASE_URL / OPENAI_API_KEY / MODEL 即可）
- INTERVIEWER_MOCK=1 时换成 mock.MockLLM（确定性的假模型）

只依赖 httpx，不依赖 openai SDK，方便你看清楚「工具调用」在线上到底长什么样。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol

import httpx

from . import config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # 模型给的是 JSON 字符串；解析、校验由 agent.py 负责

    def to_message(self) -> dict:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    model: str = ""
    latency_ms: float = 0.0


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None, *, task: str = "chat",
             meta: dict | None = None, temperature: float | None = None, max_tokens: int | None = None,
             json_mode: bool = False) -> LLMResponse: ...

    def stream_text(self, messages: list[dict], *, task: str = "chat", meta: dict | None = None) -> Iterator[str]: ...


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_thinking(text: str | None) -> str | None:
    """Qwen3 等模型可能带 <think>…</think>，面试官不需要把思考过程念出来。"""
    if text is None:
        return None
    return _THINK.sub("", text).strip()


class OpenAICompatLLM:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 60.0, max_retries: int = 2):
        self.model = model or config.model_name()
        self.base_url = (base_url or config.env("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = api_key or config.env("OPENAI_API_KEY", "EMPTY")
        self.timeout = timeout
        self.max_retries = max_retries
        self._json_mode_ok = True

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _post(self, payload: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = httpx.post(f"{self.base_url}/chat/completions", json=payload, headers=self._headers(),
                               timeout=self.timeout)
                if r.status_code == 400 and "response_format" in payload and self._json_mode_ok:
                    # 有些服务不支持 json_object，降级后重试一次
                    self._json_mode_ok = False
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()
            except (httpx.TransportError, LLMError) as e:  # 网络抖动 / 限流：指数退避重试
                last = e
                time.sleep(min(2 ** attempt, 8))
            except httpx.HTTPStatusError as e:
                raise LLMError(f"HTTP {e.response.status_code}: {e.response.text[:300]}") from e
        raise LLMError(f"LLM 请求失败（重试 {self.max_retries} 次）：{last}")

    def chat(self, messages, tools=None, *, task="chat", meta=None, temperature=None, max_tokens=None,
             json_mode=False) -> LLMResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
            payload["tool_choice"] = "auto"
        if json_mode and self._json_mode_ok:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        data = self._post(payload)
        latency = (time.perf_counter() - t0) * 1000
        msg = data["choices"][0]["message"]
        calls = [ToolCall(id=c.get("id") or f"call_{i}", name=c["function"]["name"],
                          arguments=c["function"].get("arguments") or "{}")
                 for i, c in enumerate(msg.get("tool_calls") or [])]
        usage = data.get("usage") or {}
        return LLMResponse(content=strip_thinking(msg.get("content")), tool_calls=calls,
                           usage={"prompt_tokens": usage.get("prompt_tokens", 0),
                                  "completion_tokens": usage.get("completion_tokens", 0)},
                           model=data.get("model", self.model), latency_ms=latency)

    def stream_text(self, messages, *, task="chat", meta=None) -> Iterator[str]:
        """流式输出文字（Server-Sent Events）。「按句合成语音」用它拿到第一句话。"""
        payload = {"model": self.model, "messages": messages, "stream": True}
        with httpx.stream("POST", f"{self.base_url}/chat/completions", json=payload, headers=self._headers(),
                          timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    delta = json.loads(chunk)["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta


def get_llm(model: str | None = None) -> LLM:
    """按环境返回一个 LLM。model 为空时读 MODEL。"""
    name = model or config.model_name()
    if config.is_mock() or name.startswith("mock-"):
        from .mock import MockLLM
        return MockLLM(name if name.startswith("mock-") else "mock-qwen-lora")
    return OpenAICompatLLM(model=name)


# ---------- 成本 ----------
_DEFAULT_PRICES = {  # 美元 / 百万 token（输入, 输出）。mock 模型的价格只是为了让评测表有一列可比的数。
    "mock-qwen-base": (0.05, 0.10),
    "mock-qwen-lora": (0.05, 0.10),
    "mock-cloud-large": (3.0, 15.0),
}


def prices() -> dict[str, tuple[float, float]]:
    table = dict(_DEFAULT_PRICES)
    for item in config.env("MODEL_PRICES").split(","):
        if "=" in item and ":" in item:
            name, _, pair = item.partition("=")
            pin, _, pout = pair.partition(":")
            try:
                table[name.strip()] = (float(pin), float(pout))
            except ValueError:
                pass
    return table


def cost_usd(usage: dict, model: str) -> float:
    pin, pout = prices().get(model, (0.0, 0.0))
    return (usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout) / 1_000_000
