"""工具注册表：tools/ 里一个工具一个文件，这里把它们收集起来。

① web_search      检索（search.py）
② read_resume     简历阅读（resume.py）
③ read_github     GitHub 读取（github.py）     留空，等你来写
④ make_question   出题（question.py）
⑤ grade_answer    题目评审（grader.py）
⑥ update_profile  能力分析（profile.py）
另外还有 load_skill（skills/），按需加载技能全文。
"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolError, to_text, validate_args  # noqa: F401

# 各个工具模块在函数里才导入（不在这里 import）：这样单独运行
# python -m interviewer.tools.question / python -m interviewer.tools.github 时不会出 RuntimeWarning。
# 用法不变：from interviewer.tools import question 照样能用。


def default_tools() -> list[Tool]:
    from ..skills import TOOL as skill_tool
    from . import github, grader, profile, question, resume, search
    return [search.TOOL, resume.TOOL, github.TOOL, question.TOOL, grader.TOOL, profile.TOOL, skill_tool]


# 权限：只给这场面试用得到的，并且限次。
LIMITS = {"tool_calls_per_session": 50}
