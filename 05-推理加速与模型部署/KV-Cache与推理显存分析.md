# KV-Cache 与推理显存分析

（原 `1-大模型应用基础/训练与推理.md` 中关于 SFT 数据格式的部分已并入 [03-高效微调篇/微调基础与数据构建.md](../03-高效微调篇/微调基础与数据构建.md)，这里专心把推理阶段讲透。）

## 1. 自回归推理的两个阶段：Prefill 与 Decode

大模型吐字不是一口气吐完的，而是一个 token 一个 token 往外蹦（自回归）。一次完整的请求在 GPU 上其实分成了性质完全相反的两个阶段：

![大模型自回归推理的两个阶段](../using_files/img/diagrams/05_kv_cache_prefill_decode.png)

- **Prefill（预填充）**：把你输入的一整段 Prompt 一次性喂进去，**矩阵 × 矩阵**并行算出每个输入词的 K 和 V 放进显存，最后吐出**第 1 个字**。这个阶段算力吃得很满（Compute-bound），决定了用户体感的 **TTFT（Time To First Token，首字延迟）**。
- **Decode（解码循环）**：从第 2 个字开始，每次只喂进去刚刚生成的 **1 个新词**，然后把显卡里所有几十 GB 的模型权重搬一遍算完，吐下一个字。这是典型的 **显存带宽瓶颈（Memory-bound）**，决定了 **TPOT（Time Per Output Token，吐字速度/每字延迟）**。

## 2. 什么是 KV Cache？它省了什么？

假设现在要生成第 10 个词。按因果注意力公式，第 10 个词要拿着自己的 $q_{10}$，去跟前面 1~10 所有词的 $k_1 \dots k_{10}$ 算相似度，再加权求和 $v_1 \dots v_{10}$。

如果没有缓存，每次吐一个新词都要把前面 1~9 个词的 K 和 V 重新算一遍——整句总计算量直接飙成 $O(N^2)$。

但你想一下：**前面 1~9 个词根本没变过，它们的 K 和 V 算过一次就是定值**。所以 **KV Cache** 干的事特别简单：把算过的每个历史 token 的 K 和 V 存进显存里，下次只需要算新来的那 1 个词的 $q_t, k_t, v_t$，把 $k_t, v_t$ 拼到缓存末尾，直接拿 $q_t$ 去查表就完事了。

## 3. 为什么推理时显存涨得那么多还一直占着？

推理显存主要由三块组成：`模型权重 + KV Cache + 临时计算缓冲`。其中最容易把显存撑爆、而且会随对话长度和并发数不断上涨的，就是 **KV Cache**。

我们来手算一下单条请求（`batch=1`）的 KV Cache 到底占多少显存。对于每层存一对 K 和 V（系数 `2`），假设精度是 FP16/BF16（每元素 `2 bytes`）：

$$\text{KV Cache 显存} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{seq\_len} \times \text{batch\_size} \times \text{bytes}$$

拿两个具体模型套进去算一下（假设 `seq_len = 4096`、`BF16`、`batch_size = 1`）：

1. **老式 MHA 7B 模型**（如早期 LLaMA-1 7B：$n_{\text{layers}}=32$，$n_{\text{kv\_heads}}=32$，$d_{\text{head}}=128$）：
   $$2 \times 32 \times 32 \times 128 \times 4096 \times 2 \text{ bytes} \approx \mathbf{2\text{ GB / 条请求}}$$
   如果并发拉到 16 条，光 KV Cache 就吃掉 **32 GB**，比 14GB 的模型权重本身还胖两倍多！
2. **用了 GQA 的模型**（比如 Qwen2.5-7B：$n_{\text{layers}}=28$，$n_{\text{kv\_heads}}=4$，$d_{\text{head}}=128$）：
   $$2 \times 28 \times 4 \times 128 \times 4096 \times 2 \text{ bytes} \approx \mathbf{224\text{ MB / 条请求}}$$
   直接压到了原来的 **1/9 左右**！这就是为什么上一章讲 [GQA / MLA](../02-Transformer与大模型架构/现代大模型核心机制与演进.md) 时说它是“高效推理的核心”。

另外如果你用 PyTorch 原生代码跑完 `generate()` 觉得显存“一直占着不释放”，除了没关历史 KV 缓存或引用没清，**PyTorch 的显存缓存分配器**默认也会把释放掉的显存先捏在手里留着下次复用（不归还给操作系统），想看到真实可用显存得结合 `torch.cuda.memory_allocated()` 看。

## 4. 解码与采样参数怎么调？

模型最后输出的是词表上每个词的概率分布，怎么从里面挑出下一个词，就是下面这几个参数在管：

- **Greedy Search（贪婪解码）**：每次硬选概率最高的那个词（等价于 `temperature=0` 或 `do_sample=False`）。确定性强，但容易写死板甚至陷入复读。
- **Beam Search（束搜索）**：每步保留概率最高的 `k` 条候选路径。翻译/摘要时代常用，现在开放对话里用得少（耗时且容易输出套话）。
- **`temperature`（温度，常用 `0.0 ~ 1.2`）**：在 `softmax` 之前把 logits 除以温度 $T$。
  - $T$ 越接近 0，概率越集中在头部词，回答稳、准、确定性强；
  - $T$ 越大，分布越平，低概率词也有机会被抽中，更有创意但也更容易瞎编。
- **`top_k`**：只保留概率最高的前 `k` 个词，剩下的全归零重归一化。
- **`top_p`（Nucleus Sampling，核采样，常用 `0.8 ~ 0.95`）**：从高到低累加概率，刚超过 `p` 就一刀切掉尾巴。比固定 `top_k` 更灵活（模型很笃定时候选池就自动变窄，不确定时变宽）。
- **`repetition_penalty`（重复惩罚，常用 `1.0 ~ 1.15`）**：压低已经生成过的词的概率，治复读机。别调太高（如 >1.3），不然正常专有名词反复出现时会被强行改错。

**日常业务怎么配：**
- 代码生成、JSON 抽取、RAG 严格问答：`temperature=0 ~ 0.2`，尽量少瞎编。
- 普通聊天助手：`temperature=0.6 ~ 0.7`, `top_p=0.9`。
- 创意写作、起标题：`temperature=0.8 ~ 1.0`, `top_p=0.95`。

> 顺带提一个常见的误区：回答开头提到的“模型具备推理能力”在工程口语里通常指 **Inference**（用训好的权重做前向预测）；而像 DeepSeek-R1、o1 那种长思维链解题叫 **Reasoning**（逻辑推理），别把俩中文翻译混了。

### Reference(参考文档)

* [Transformer KV Cache 原理解析（HuggingFace 博客）](https://huggingface.co/blog/not-lain/kv-caching)
* [LLM 推理显存估算参考](https://blog.eleuther.ai/transformer-math/)
