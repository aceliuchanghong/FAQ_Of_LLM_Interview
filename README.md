## FAQ_Of_LLM_Interview

大模型算法学习笔记与面试记录仓库。

之前目录建得比较早、也比较零散，好多章节只留了空文件名。这次按**从基础到工程落地**的学习顺序重新整理了一遍，补齐了算法、微调、分布式训练、推理部署、强化学习对齐、文档处理与 RAG 等确定性知识内容，并配好了示意图；原来的面试记录整体挪到了 `99-面试问题记录/`，内容原样保留。

- [面试必问问题](面试必问问题.md)
- [工作职业规划](工作职业规划.md)

---

### 学习路线与目录导航

| 章节 | 主要内容 | 章节文档 |
| :--- | :--- | :--- |
| **[01-机器学习与深度学习基础](01-机器学习与深度学习基础/README.md)** | 聚类/分类/GBDT、PyTorch 张量与梯度下降、CNN/YOLO、RNN→LSTM/GRU | [聚类与分类](01-机器学习与深度学习基础/传统机器学习-聚类与分类.md) · [PyTorch入门](01-机器学习与深度学习基础/PyTorch入门与张量操作.md) · [搭建神经网络](01-机器学习与深度学习基础/PyTorch搭建神经网络.md) · [CNN](01-机器学习与深度学习基础/CNN卷积神经网络基础.md) · [YOLO实战](01-机器学习与深度学习基础/YOLO目标检测实战.md) · [RNN](01-机器学习与深度学习基础/RNN循环神经网络基础.md) · [TensorFlow](01-机器学习与深度学习基础/TensorFlow简介.md) |
| **[02-Transformer与大模型架构](02-Transformer与大模型架构/README.md)** | Transformer 结构、手写代码、GPT/BERT/T5、现代 LLM 改造（BPE/RoPE/GQA/MLA/RMSNorm/SwiGLU/MoE） | [Transformer结构](02-Transformer与大模型架构/Transformer模型结构.md) · [手写Transformer](02-Transformer与大模型架构/PyTorch从0开始编写Transformer.md) · [GPT/BERT/T5](02-Transformer与大模型架构/经典语言模型-GPT_BERT_T5.md) · [现代核心机制与演进](02-Transformer与大模型架构/现代大模型核心机制与演进.md) |
| **[03-高效微调篇](03-高效微调篇/README.md)** | SFT 数据与显存估算、Prompt/Prefix/P-Tuning v1&v2、LoRA/QLoRA、权重合并与避坑、超参详解 | [微调基础与数据](03-高效微调篇/微调基础与数据构建.md) · [Prompt-Tuning](03-高效微调篇/Prompt-Tuning原理与实战.md) · [Prefix-Tuning](03-高效微调篇/Prefix-Tuning原理与实战.md) · [P-Tuning](03-高效微调篇/P-Tuning原理与实战.md) · [LoRA与QLoRA](03-高效微调篇/LoRA与QLoRA原理与实战.md) · [PEFT进阶与避坑](03-高效微调篇/PEFT进阶操作与避坑指南.md) · [参数详解](03-高效微调篇/微调训练参数详解.md) |
| **[04-分布式训练篇](04-分布式训练篇/README.md)** | 训练显存账、DDP/TP/PP、集合通信、DeepSpeed ZeRO 1/2/3 与 Offload、Accelerate 封装 | [分布式与环境配置](04-分布式训练篇/分布式训练与环境配置.md) · [DeepSpeed原理与实战](04-分布式训练篇/DeepSpeed原理与实战.md) · [Accelerate进阶](04-分布式训练篇/Accelerate使用进阶.md) |
| **[05-推理加速与模型部署](05-推理加速与模型部署/README.md)** | Prefill/Decode、KV Cache 显存计算、解码参数、FP16/BF16/INT4/AWQ/GPTQ/GGUF、vLLM/SGLang/Ray | [KV-Cache与显存分析](05-推理加速与模型部署/KV-Cache与推理显存分析.md) · [量化原理与方法](05-推理加速与模型部署/模型量化原理与方法.md) · [推理框架与部署](05-推理加速与模型部署/推理框架与部署实战.md) |
| **[06-强化学习与大模型对齐](06-强化学习与大模型对齐/README.md)** | MDP、Bellman、Q-Learning/DQN、Actor-Critic、RLHF/PPO、DPO、GRPO/GSPO | [强化学习核心概念](06-强化学习与大模型对齐/强化学习核心概念.md) · [RLHF与PPO](06-强化学习与大模型对齐/大模型对齐-RLHF与PPO.md) · [DPO与GRPO](06-强化学习与大模型对齐/新一代对齐算法-DPO与GRPO.md) |
| **[07-文档处理与RAG应用](07-文档处理与RAG应用/README.md)** | PDF/OCR 解析与切块、向量数据库与 ANN 索引、BM25+RRF+Rerank、API 调用与 Agent/LangGraph | [文档解析与切块](07-文档处理与RAG应用/文档解析与切块策略.md) · [向量库与检索优化](07-文档处理与RAG应用/向量数据库与检索优化.md) · [API与Agent入门](07-文档处理与RAG应用/大模型API调用与Agent入门.md) |
| **99-面试问题记录** | 2024 / 2025 / 2026 历次真实面试记录与总结（原 `3-面试问题记录/` 迁移，内容未改） | `99-面试问题记录/` |
| **[pytorch](pytorch/readme.md)** | 配套练手代码（梯度下降、CNN、文本分类、从零实现 Transformer）与测试数据 | [`pytorch/readme.md`](pytorch/readme.md) |

---

### 必备前置资料

阅读前如果觉得数学公式或强化学习前置看着吃力，可以先翻翻下面两个合集：
- [数学知识合集](https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzU2NDAxMDMxOQ==&action=getalbum&album_id=3783886508759777283)（线代、多元微积分、概率统计）
- [强化学习系列教程](https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzU2NDAxMDMxOQ==&action=getalbum&album_id=3994192799708102658)

其它目录说明：
- `using_files/`：全库图片资产（新增示意图集中在 `using_files/img/diagrams/`）、Attention 原始论文 PDF 与历史项目实验文件。
- `thoughts_on_llm/`：关于 AI 时代的随想记录。
- `z_utils/`：平时顺手存的实用 Python 工具脚本。

### *Star History*
[![Star History Chart](https://star-history.dera.page/svg?repos=aceliuchanghong/FAQ_Of_LLM_Interview&type=Date)](https://star-history.dera.page/#aceliuchanghong/FAQ_Of_LLM_Interview&type=Date)
