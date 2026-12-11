# AI 面试官

一个会读简历、查岗位、出题、追问、打分的面试官智能体。没有用 Agent 框架，循环就写在一个文件里，从头到尾都能读懂。

## 先跑起来

需要 Python 3.10 以上。默认是模拟模式：模型是假的，按规则回答，不要 key，也不要 GPU。

```bash
pip install -r requirements.txt
cp .env.example .env
python -m interviewer --trace      # 在终端里面试一场，--trace 会打印每一步用了哪个工具
python -m interviewer.server       # 或者打开网页：http://localhost:7860
```

## 换成真的模型

改 `.env` 里的四行。任何兼容 OpenAI 接口、支持工具调用的服务都可以。

```bash
INTERVIEWER_MOCK=0
OPENAI_BASE_URL=http://localhost:11434/v1   # 例如本机的 Ollama
OPENAI_API_KEY=EMPTY
MODEL=your-model
```

## 每个零件在哪里

| 零件 | 文件 | 它做什么 |
|---|---|---|
| 门口 | `interviewer/server.py` | 收到你说的话，每个人的会话分开 |
| 循环 | `interviewer/agent.py` | 问模型 → 动手 → 把结果放回去 → 再问，直到说完 |
| 人设 | `interviewer/prompts.py` | 身份、目标、流程、规则、边界 |
| 上下文 | `interviewer/memory.py` | 决定模型这一次能看到什么 |
| 脑子 | `interviewer/llm.py` | 调用大模型 |
| 安检 | `interviewer/agent.py` 的 `_execute` | 没有这个工具、参数不对、不是本人的数据，都挡回去 |
| 手 | `interviewer/tools/` | 一个工具一个文件 |
| 技能 | `interviewer/skills/` | 平时只放目录，用到才加载全文 |
| 听和说 | `interviewer/voice/` | 语音识别和语音合成 |

**第一次读，按这个顺序看：** `prompts.py` → `agent.py` 的循环 → `tools/resume.py` → `agent.py` 的 `_execute`。

## 六个工具

| 工具 | 文件 | 做什么 |
|---|---|---|
| `web_search` | `tools/search.py` | 查岗位要求，默认读离线样例 |
| `read_resume` | `tools/resume.py` | 读简历，手机号和邮箱先打码 |
| `read_github` | `tools/github.py` | 读公开的 GitHub。**这个工具故意留空，等你来写** |
| `make_question` | `tools/question.py` | 出题 |
| `grade_answer` | `tools/grader.py` | 代码题跑测试，问答题按评分标准打分 |
| `update_profile` | `tools/profile.py` | 汇总能力画像 |

`read_github` 大约 15 行，文件里写好了步骤。没写完之前，面试官会跳过它，其余功能不受影响。

## 用之前要知道

- 示例简历、搜索结果和题库都是教学用的示例数据，人物和公司是虚构的。
- 批改代码题会真的运行候选人的代码。有超时和内存限制，但不是完整的沙箱。放到网上给别人用之前，请放进隔离的容器，或者设 `GRADER_ALLOW_CODE=0`。
- 服务里没有限流和花费上限，公开之前要自己加。
- 克隆声音必须有本人同意。仓库里不包含克隆模型。
- 仓库里没有任何密钥，`.env` 不会被提交。
