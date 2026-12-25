# 05 推理加速与模型部署

模型训好了，真拉到线上跑用户请求时，你会碰到另一组完全不同的问题：首字出来要等 5 秒怎么办？高并发一上来显存直接炸了怎么办？一张 24G 卡能不能塞下 32B 模型？

这一章按“先看懂耗时和显存花在哪 → 再把权重和计算压小 → 最后用专业推理引擎部署上线”的顺序整理。

## 学习顺序

1. **[KV-Cache与推理显存分析](KV-Cache与推理显存分析.md)**
   Prefill 与 Decode 两个阶段为什么硬件瓶颈完全不同、KV Cache 省了什么又吃了多少显存（带 7B / 70B 手算）、以及 `temperature` / `top_p` 等解码参数怎么调。
2. **[模型量化原理与方法](模型量化原理与方法.md)**
   FP32 / FP16 / BF16 / INT8 / INT4 / NF4 到底差在哪，对称/非对称量化直觉，PTQ vs QAT，以及 LLM.int8()、GPTQ、AWQ、GGUF 怎么选。
3. **[推理框架与部署实战](推理框架与部署实战.md)**
   为什么线上不用原生 HuggingFace `generate()`，vLLM 核心三板斧（PagedAttention / Continuous Batching / Prefix Caching），vLLM vs SGLang vs LMDeploy vs Ollama 对比，以及单卡量化与多卡 Ray 部署命令。
