# 大模型 API 调用与 Agent 入门

## 1. 直接调大模型 SDK（OpenAI / Claude / 国产兼容接口）

现在主流模型基本都兼容 **OpenAI Chat Completions 接口规范**（包括 DeepSeek、Qwen/百炼、vLLM 本地部署的服务），学会一套写法换个 `base_url` 和 `model` 就能到处切。

```python
import os
from openai import OpenAI

# 调 OpenAI 时可去掉 base_url；调国内平台或本地 vLLM 直接改 base_url 即可
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)

# 流式输出（线上对话推荐，大幅改善首字等待体感）
stream = client.chat.completions.create(
    model="gpt-4o-mini",  # 本地 vLLM 则填部署时的模型名
    messages=[
        {"role": "system", "content": "你是一个简洁直接的技术助手。"},
        {"role": "user", "content": "用三句话解释什么是 KV Cache。"},
    ],
    temperature=0.3,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content or ""
    print(delta, end="", flush=True)
```

调 **Anthropic（Claude）** 用官方 SDK 也差不多：

```python
import anthropic

client = anthropic.Anthropic()  # 默认读取环境变量 ANTHROPIC_API_KEY
message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    temperature=0,
    messages=[
        {"role": "user", "content": "用 Python 写一个快速排序，加简短注释。"}
    ],
)
print(message.content[0].text)
```

> 小提醒：以前老笔记里写死了本地代理 `127.0.0.1:10809` 和 `gpt-4-1106-preview` / `claude-3-opus`，现在真需要走代理的话建议放到环境变量 `HTTP_PROXY` / `HTTPS_PROXY` 里，别硬编码在代码里，模型名也要及时换成在役版本。

---

## 2. 从“只会聊天”到“能干活”：Function Calling

大模型本身是看不到今天天气、查不到公司数据库、也发不了邮件的。**Function Calling（Tool Use，工具调用）** 的原理其实一点都不神秘，就是 **3 步握手**：

1. **你先告诉模型有哪些工具**：把函数名、用途说明和参数 JSON Schema 一起传进请求的 `tools` 参数里；
2. **模型不直接执行代码，而是输出调用意图**：当模型觉得需要查外部数据时，会返回类似 `{"name": "get_weather", "arguments": {"city": "上海"}}` 的结构化 JSON；
3. **你的代码真正去执行这个函数**，再把结果塞进 `role: "tool"` 消息里喂回给模型，由模型组织成最终人话回答。

（所以“大模型自己黑进数据库”是不存在的，执行权限始终攥在你的后端代码手里。）

---

## 3. Agent 核心概念与常见范式

普通 **Chain（链式调用）** 是写死流程：`检索 -> 拼提示词 -> 调模型 -> 输出`；
**Agent（智能体）** 的核心是**把“下一步干什么”的决策权交给了大模型**——让它根据上一步观察到的结果循环判断：还要不要再调工具、换个关键词再查一次、还是直接回答用户。

### 常见 3 种开发范式

- **ReAct（Reasoning + Acting）**：边想边干。循环 `思考（Thought）→ 调工具（Action）→ 看结果（Observation）`，直到信息够了再输出最终答案。最通用、调试直观，但步骤多了容易绕弯或陷入死循环（务必设 `max_iterations`）。
- **Plan-and-Execute（先规划再执行）**：先把复杂大任务拆成 1、2、3、4 步清单，再挨个派工具去执行，每步做完按情况调整计划。适合步骤明确的调研报告、数据分析类长任务。
- **Reflection（自我反思）**：生成初稿后让另一个角色（或另一轮提示）挑刺打分，再回头改一版。写代码跑报错自修很管用，缺点是 token 消耗和耗时直接翻倍。

### 记忆机制怎么做？

- **短期记忆（当前会话内）**：
  - 滑动窗口（只留最近 $N$ 轮，控成本防超长）；
  - 概要缓存（老对话压成一段摘要，关键条件如用户预算、约束别丢）。
- **长期记忆（跨会话沉淀）**：
  - 结构化画像库（PostgreSQL 等存稳定属性，如偏好、权限、历史订单状态）；
  - 向量记忆库（把历史对话要点/业务知识向量化，新问题进来按需捞）。

---

## 4. 框架生态：LangChain 与 LangGraph

早期搭 RAG / Agent 最常见的是 **LangChain**，它把模型 I/O、检索组件、工具、LCEL 链表达式和调试追踪（LangSmith）分了几层：

![LangChain 架构分层](../using_files/img/LangChain/langchain_stack.png)

下面是一个典型的 LangChain Agent 串联写法（原笔记保留，老版本依赖注意对应新版包名）：

```python
from langchain_community.vectorstores import FAISS
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools.retriever import create_retriever_tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain import hub
from langchain.agents import create_openai_functions_agent, AgentExecutor

# 1. 构建向量检索工具
vector = FAISS.from_documents(documents, OpenAIEmbeddings())
retriever_tool = create_retriever_tool(
    vector.as_retriever(),
    "doc_search",
    "Search internal knowledge base documents before answering domain questions.",
)

# 2. 构建搜索工具并汇总
search_tool = TavilySearchResults()  # 需设置环境变量 TAVILY_API_KEY
tools = [search_tool, retriever_tool]

# 3. 绑定 LLM、Prompt 创建 Agent 执行器
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = hub.pull("hwchase17/openai-functions-agent")
agent = create_openai_functions_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

agent_executor.invoke({"input": "帮我查一下今天的行业动态和内部产品说明。"})
```

### 为什么现在做复杂 Agent 更常用 LangGraph？

真正往线上落地后会发现，LangChain 早期封装得太黑盒了，而且 `AgentExecutor` 很难表达“先走审批再往下跑”“失败了退回上一步重试”“三个子 Agent 协作”这种带分支和循环的流程。

**LangGraph** 用**有向状态图（State Graph）**来搭 Agent，把每一步写成明确可控的节点（Node）、分支写成条件边（Conditional Edge），而且原生支持：
- **状态持久化（Checkpoint）**：任务跑一半中断能接上；
- **Human-in-the-loop（人工介入）**：遇到发邮件、改数据库、退款这类高危动作自动 `interrupt` 暂停，等人点了确认再继续往下走；
- 调试追踪一般可以配 **LangSmith** 或开源自部署的 **Langfuse**。

### Reference(参考文档)

* [OpenAI API Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)
* [LangChain 官方文档](https://python.langchain.com/docs/introduction/)
* [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
