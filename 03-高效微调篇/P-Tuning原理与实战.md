# P-Tuning 原理与实战（v1 & v2）

网上很多文章把 P-Tuning v1、v2 和 Prefix-Tuning 混成一团讲（包括我以前早期记的笔记也写岔过，说什么“P-Tuning 微调整个模型”），这里彻底捋顺。

## 1. 先有背景：PET 完形填空范式

早期做 NLU（自然语言理解，比如情感分类、实体关系判断），大家爱用 **PET（Pattern-Exploiting Training）**：借一个自然语言模板，把分类题改成完形填空。比如：

> 原句：“这家餐厅菜不错。”
> 套模板：“这家餐厅菜不错。总体来说，这是一家 `[MASK]` 餐厅。”

然后用 BERT 的 MLM（完形填空）预测 `[MASK]` 位置上是“好”还是“差”。

痛点跟 Prompt-Tuning 一样：**手工写的模板太玄学了**。加个标点或者把“总体来说”换成“我觉得”，效果能差出好几个点。

## 2. P-Tuning v1（清华 2021）

![四种软提示方法对比](../using_files/img/diagrams/03_prompt_prefix_ptuning.png)

**P-Tuning v1** 做了两个很关键的设计：

1. **连续伪 token，而且位置很灵活**：不再写死自然语言模板，而是放几个可训练的连续伪 token `[P1] [P2] ... [Pm]`。和 Prompt-Tuning 只能拼在开头不同，v1 允许把伪 token 插在输入模板的**任意位置**（开头、中间、句子前后都行），还可以留几个真实词当锚点（Anchor，比如保留一个 `"资本"` 提示模型这是问国家首都）。
2. **加一个 Prompt Encoder（BiLSTM + MLP）**：作者发现如果直接单独优化每个伪 token 的向量，它们彼此孤立，很容易掉进局部最优。所以训练时先把伪 token 喂进一个双向 LSTM 加两层 MLP（图里第 2 列），由这个小网络把彼此有联系的向量吐出来，再拼进冻结的预训练模型（v1 主要面向 GPT/BERT 做 NLU）。

> 顺便纠正一个常见误解：v1 也可以配合微调主干用，但在大模型少样本/冻结场景下，核心卖点是**冻住主干模型，只训练 Prompt Encoder**；而且推理时那个 BiLSTM+MLP 也不用带着跑，训完把生成的连续向量直接存下来就行。

### v1 的短板在哪里？

v1 还是**只在输入层（Embedding）**插伪 token。结果跟 Prompt-Tuning 撞了同一堵墙：
- 模型很大（比如 10B+）时还不错；
- 一旦遇到 **1B~3B 以下的小模型**，或者像命名实体识别（NER）、阅读理解抽片段（Span）这种**序列标注类硬任务**，效果明显打不过全量微调。

## 3. P-Tuning v2（清华 2022）

**P-Tuning v2** 说白了就是：看到 [Prefix-Tuning](Prefix-Tuning原理与实战.md) 在每一层都插前缀挺好使，干脆把它搬过来升级成 **Deep Prompt Tuning**，顺手做了几项减法：

1. **每一层都注入连续提示**：不再只在第 0 层拼，而是给 Transformer 的**每一层**都挂上独立的连续前缀向量（类似 Prefix-Tuning），直接撬动深层注意力，哪怕 300M 的 BERT-Large 也能在难任务上打平全量微调。
2. **去掉 Prompt Encoder 重参数化**：v2 发现用不用 BiLSTM/MLP 看具体任务和模型大小，很多时候干脆直接优化每层的前缀向量反而更省事、更稳。
3. **去掉 Verbalizer（答案词映射）**：以前完形填空还得费劲把标签映射成某个中文词（比如“积极→好”），遇到多分类和序列标注根本没法映射。v2 直接回归最朴素的**线性分类头**，跟普通微调接法一模一样，通用性拉满。

（顺带一提，当年的 ChatGLM-6B 官方微调脚手架里自带的 `P-Tuning v2` 就是这套思路。）

## 4. 三者核心异同对照

| 对比项 | P-Tuning v1 | Prefix-Tuning | P-Tuning v2 |
| :--- | :--- | :--- | :--- |
| 注入位置 | 仅输入层（可放任意位置） | 每一层 Attention 的 K/V 前 | 每一层 Attention 的 K/V 前 |
| 额外映射网络 | BiLSTM + MLP（训练用） | MLP 重参数化（训练用） | 可选，默认常直接优化 |
| 主打任务 | NLU（完形填空/PET） | NLG（摘要/表格转文本） | 通用 NLU（含序列标注）& 生成 |
| 输出头 | 依赖 Verbalizer 词映射 | 正常 LM Head 生成 | 常规线性分类头 / LM Head |
| 小模型效果 | 偏弱 | 较好 | 接近/打平全量 |

## 5. HuggingFace PEFT 实战代码

`peft` 里用 `PromptEncoderConfig` 对应 P-Tuning v1（可以选 `MLP` 或 `LSTM` 作为 Prompt Encoder）；要做 P-Tuning v2 这种全层前缀注入，直接用上一篇的 `PrefixTuningConfig`（设 `prefix_projection=False` 就是不带 MLP 重参数化的标准深层前缀）：

```python
from transformers import AutoModelForSequenceClassification
from peft import PromptEncoderConfig, PromptEncoderReparameterizationType, TaskType, get_peft_model

model_name = "bert-base-chinese"
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

# P-Tuning v1 配置（使用 BiLSTM 作为 Prompt Encoder）
ptuning_v1_config = PromptEncoderConfig(
    task_type=TaskType.SEQ_CLS,
    num_virtual_tokens=16,
    encoder_reparameterization_type=PromptEncoderReparameterizationType.LSTM,
    encoder_hidden_size=256,
    encoder_num_layers=2,
)

model = get_peft_model(model, ptuning_v1_config)
model.print_trainable_parameters()
```

如果是做 LLM 的 **P-Tuning v2**，把上面的 config 换成：

```python
from peft import PrefixTuningConfig, TaskType

# 对应 P-Tuning v2：每层注入前缀，不做 MLP 重参数化
ptuning_v2_config = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=16,
    prefix_projection=False,
)
```

### Reference(参考文档)

* [GPT Understands, Too（P-Tuning v1 原论文）](https://arxiv.org/abs/2103.10385)
* [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally（原论文）](https://arxiv.org/abs/2110.07602)
* [HuggingFace PEFT Prompt Encoder 文档](https://huggingface.co/docs/peft/package_reference/p_tuning)
