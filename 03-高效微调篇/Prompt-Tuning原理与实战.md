# Prompt-Tuning 原理与实战

## 1. 为什么会有 Prompt-Tuning？

用大模型的时候大家肯定都干过“调 Prompt”的活：同一句话，写“请判断情感：”准确率 70%，改成“下面这句话表达了什么情绪？请只回答积极或消极。”准确率就涨到 85%。

这种手工写的自然语言叫 **Hard Prompt（硬提示）**，痛点很明显：
- 挑字眼全靠玄学试错，换个词效果可能上下跳 10 个点；
- 受限于词表，只能选人类写得出来的离散词，表达空间很窄；
- 每个任务都要手工维护一堆提示词。

**Prompt-Tuning**（Google 2021）的想法非常直白：**既然词进了模型第一步反正都要查表变成连续向量（Embedding），那干脆直接把前面那段“提示词”换成一组可训练的连续浮点向量（Soft Prompt）**。模型主体参数全部冻死不动，训练时只通过反向传播去改这几十个向量就行。

## 2. 原理与结构

![四种软提示方法对比](../using_files/img/diagrams/03_prompt_prefix_ptuning.png)

看最左边那一列。假设原本输入句子经过 Embedding 层变成向量序列 $E(x) \in \mathbb{R}^{n \times d}$（$n$ 是句子长度，$d$ 是隐藏维度）。Prompt-Tuning 就在它**最前面**直接拼上 $l$ 个可训练的虚拟向量 $P \in \mathbb{R}^{l \times d}$：

$$\tilde{X} = [P; \, E(x)] \in \mathbb{R}^{(l+n) \times d}$$

然后把 $\tilde{X}$ 照常扔进完全冻结的 Transformer 里跑前向、算 loss、反向传播——注意，**梯度一路传回最前面，只更新 $P$**，中间几十亿参数纹丝不动。

### 参数量少到离谱

举个例子：隐藏维度 $d = 4096$，软提示长度 $l = 20$，总共可训练参数只有：
$$20 \times 4096 = 81{,}920 \text{ 个}$$
不到 8 万个参数！跟 7B 模型比，占了不到 `0.001%`。多任务部署的时候特别爽：显存里只挂一份基座，来任务 A 就换 A 的那几十 KB 小矩阵，来任务 B 换 B 的。

### 一个很关键的论文结论

原论文做实验发现了一个挺反直觉的现象：**Prompt-Tuning 的效果高度依赖模型规模**。
- 在几亿参数的小模型（比如 T5-Small / Base）上，Prompt-Tuning 和全量微调差距很大；
- 但当模型放大到 **10B 以上**（T5-XXL 11B），Prompt-Tuning 的效果会迅速逼近甚至追平全量微调！

大白话解释就是：模型本身足够聪明、底子足够厚时，你只需要在门口轻轻“提醒”一下它就懂怎么干了；小模型没那么聪明，只动门口几个向量它转不过弯来。

另外初始化也有个小窍门：与其纯随机初始化 $P$，不如用任务相关的真实词（比如分类任务用 `"分类 积极 消极"`）经过原模型 Embedding 查出来的向量做初始值，或者从词表里采高频词的向量初始化，收敛会快很多。

## 3. HuggingFace PEFT 实战代码

用 `peft` 库跑 Prompt-Tuning 只需要配一个 `PromptTuningConfig`：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model

model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

# 配置 Soft Prompt：用自然语言初始化比纯随机更稳
peft_config = PromptTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    prompt_tuning_init=PromptTuningInit.TEXT,
    prompt_tuning_init_text="请判断下面这段客户反馈的情感倾向，只输出积极、中性或消极：",
    num_virtual_tokens=20,          # 软提示向量个数（会占掉 20 个上下文长度）
    tokenizer_name_or_path=model_name,
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
# 通常只会看到 0.001% 左右的可训练参数
```

后面接正常的 `Trainer` 训练就行，保存时 `model.save_pretrained("./prompt_adapter")` 只会存几十到几百 KB 的文件。

## 4. 优缺点与什么时候用它

- **优点**：参数极少、切换多任务几乎零成本；完全不改基座权重，没有灾难性遗忘。
- **缺点**：
  - 在小模型（<10B）和复杂推理/强格式遵循任务上，表达能力确实打不过 LoRA 和全量；
  - `num_virtual_tokens` 会白白吃掉一段输入上下文长度；
  - **不能像 LoRA 一样合并进基座权重**，推理时多出来的虚拟 token 仍要走一遍 Attention 计算；
  - 优化起来往往需要比全量大得多的学习率（比如 `1e-2` 甚至 `3e-2`），不然动半天 loss 不降。

日常做项目如果主力是 7B/8B 级别模型，大多数时候还是直接上 [LoRA / QLoRA](LoRA与QLoRA原理与实战.md) 最省心；但如果你想搞懂后面 Prefix-Tuning 和 P-Tuning 的来龙去脉，Prompt-Tuning 就是最清楚的起点。

### Reference(参考文档)

* [The Power of Scale for Parameter-Efficient Prompt Tuning（原论文）](https://arxiv.org/abs/2104.08691)
* [HuggingFace PEFT Prompt Tuning 文档](https://huggingface.co/docs/peft/conceptual_guides/prompting)
