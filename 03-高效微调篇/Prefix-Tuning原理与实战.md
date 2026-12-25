# Prefix-Tuning 原理与实战

## 1. 承接上一篇的痛点

看完了 [Prompt-Tuning](Prompt-Tuning原理与实战.md)，你会发现它有个挺明显的瓶颈：**软提示只贴在最底层的输入 Embedding 上**。等到信号穿过二三十层 Transformer，最前面那几个虚拟向量早就被稀释得差不多了，很难精准影响深层网络里的注意力分配。而且模型一小于 10B，光靠改门口的向量就明显力不从心。

**Prefix-Tuning**（Stanford 2021，主打 NLG 生成任务，如表格转文本、摘要）给出的方案很干脆：**既然只在输入层插不够力，那我在 Transformer 的每一层都插！**

## 2. 核心原理：每层 K/V 前面拼“虚拟前缀”

![四种软提示方法对比](../using_files/img/diagrams/03_prompt_prefix_ptuning.png)

看图里第 3 列。对于一个 $L$ 层的 Transformer，冻结所有预训练参数，然后在**每一层** Self-Attention 计算时，往原本的 Key 矩阵 $K$ 和 Value 矩阵 $V$ 前面，各拼上一段长度为 $l$ 的可训练前缀向量 $P_K^{(i)}, P_V^{(i)} \in \mathbb{R}^{l \times d}$：

$$K' = [P_K^{(i)}; \, K], \qquad V' = [P_V^{(i)}; \, V]$$

Query $Q$ 不拼，这样真实序列的每一个 token 在做注意力时，都能顺便去“看一眼”这段前缀里存着的任务指示信息。

- 对于自回归模型（如 GPT）：输入形式相当于 `[PREFIX; x; y]`
- 对于 Encoder-Decoder 模型（如 BART/T5）：Encoder 和 Decoder 两边都插，相当于 `[PREFIX; x | PREFIX'; y]`

### 为什么训练时还要多套一个 MLP？（重参数化）

论文作者实验时踩到一个坑：如果直接拿随机初始化的 $P_K, P_V$ 去用 Adam 优化，训练特别不稳定，性能时好时坏，对学习率非常敏感。

于是他们用了个挺聪明的技巧——**重参数化（Reparameterization）**：
不直接优化那一大坨 $P_\theta$，而是先放一个维度小很多的矩阵 $P'_\theta$，然后过一个两层的 MLP（中间带 `tanh` 激活）映射出每一层真正要拼的 $P_K, P_V$：

$$P_\theta = \text{MLP}(P'_\theta)$$

这样各层的前缀就通过共享的小网络连起来了，训练过程稳得多。最妙的是：**训练一结束，直接用 MLP 算一遍把最终的 $P_K, P_V$ 存下来，那个临时 MLP 就可以直接扔掉！** 推理时不增加任何多余的 MLP 计算。

### 和 Prompt-Tuning 到底差在哪？

- Prompt-Tuning 只在**第 0 层（Embedding）**拼，参数量极少（几万），大厂 10B+ 模型好用；
- Prefix-Tuning 在**每一层 Attention 的 K 和 V** 前面都拼，参数量一般占总参数的 `0.1% ~ 1%`，表达力强多了，在中小模型和生成任务（摘要/Table-to-Text）上明显更稳。

## 3. HuggingFace PEFT 实战代码

`peft` 里用 `PrefixTuningConfig` 就能直接跑起来：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PrefixTuningConfig, TaskType, get_peft_model

model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

peft_config = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=20,          # 每层 K/V 前面拼接的虚拟前缀长度
    prefix_projection=True,         # True = 开启 MLP 重参数化，训练更稳（训练完只保留前缀矩阵）
    encoder_hidden_size=512,        # MLP 隐藏层维度（仅在 prefix_projection=True 时生效）
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
```

注意一个小细节：如果模型用了 **GQA**（比如 Qwen/LLaMA-3，KV 头数少于 Q 头数），PEFT 会自动根据 `num_key_value_heads` 生成对应形状的前缀 KV 矩阵，不过老版本 `transformers` / `peft` 偶尔在配合 `use_cache=True` 或 FlashAttention 时会报 shape 不匹配的错，遇上时先升级库或检查 `dynamic_cache` 兼容性。

## 4. 优缺点与实战感受

- **优点**：比 Prompt-Tuning 强不少，生成任务上表现接近全量；冻结基座权重，多任务共用一个底座切换方便。
- **缺点**：
  - 前缀直接拼进每层的 K 和 V，会**占用宝贵的上下文长度**（你设了 30 个虚拟 token，有效窗口就少 30）；
  - 无法像 LoRA 那样直接加回 $W_0$ 实现零延迟合并；
  - 前缀长度不是越长越好：太短学不动，太长容易过拟合而且白吃 KV Cache 显存，一般 10~30 就差不多了。

> 说句大实话：现在工程里做对话/指令微调，Prefix-Tuning 已经不如 LoRA 流行了（主要是 LoRA 能合并权重、不占上下文长度、跟 vLLM 部署无缝对接），但理解它对你读懂后面 **P-Tuning v2** 非常关键——因为 P-Tuning v2 的本质就是把 Prefix-Tuning 的思路搬到了 NLU 领域。

### Reference(参考文档)

* [Prefix-Tuning: Optimizing Continuous Prompts for Generation（原论文）](https://arxiv.org/abs/2101.00190)
* [HuggingFace PEFT Prefix Tuning 文档](https://huggingface.co/docs/peft/conceptual_guides/prefix_tuning)
