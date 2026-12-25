# 07 文档处理与 RAG 应用

大模型再聪明，也有两个天然短板：一是不知道你们公司内部文档和最新数据，二是问偏门细节容易一本正经地胡说。工程里最省钱靠谱的解法就是 **RAG（检索增强生成）**，再加上 **Function Calling / Agent** 让模型能自己查库、调接口、干具体的活。

这一章按数据从文件里爬出来、一路走到答案吐出去的顺序拆成三篇：

## 学习顺序

1. **[文档解析与切块策略](文档解析与切块策略.md)**
   RAG 端到端全链路总览；PDF 多栏/表格/扫描件怎么解析不翻车；5 种常用切块（Chunking）策略和父子分块实战经验。
2. **[向量数据库与检索优化](向量数据库与检索优化.md)**
   Embedding 相似度度量、IVF / HNSW / PQ 索引直觉与选型树、5 款主流向量库对比和 Milvus 代码（原笔记保留），再加上混合检索（Dense + BM25）、RRF 手算例、Rerank 精排和查询增强。
3. **[大模型API调用与Agent入门](大模型API调用与Agent入门.md)**
   OpenAI / Anthropic / 国内兼容接口调用模板（含流式输出）、Function Calling 工具调用原理、Agent 常用范式（ReAct / Plan-and-Execute / Reflection）与短长期记忆，以及 LangChain 架构分层和 LangGraph 简介。
