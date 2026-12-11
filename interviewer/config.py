"""所有配置都从环境变量读。读一次 .env（如果有），不依赖 python-dotenv。"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
DATA = PKG / "data"


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def flag(key: str, default: bool = False) -> bool:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def is_mock() -> bool:
    """INTERVIEWER_MOCK=1：假 LLM / ASR / TTS，无需任何 key 和 GPU。"""
    return flag("INTERVIEWER_MOCK", False)


def model_name() -> str:
    return env("MODEL", "mock-qwen-lora" if is_mock() else "interviewer-lora")
