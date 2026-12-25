# LoRA 与 QLoRA 原理与实战

前面几种方法要么只在输入端折腾（Prompt / P-Tuning v1），要么每层往 K/V 前拼前缀白吃上下文长度（Prefix / P-Tuning v2）。更早还有一种叫 **Adapter Tuning** 的思路：在 Transformer 层里面串行塞两个小全连接层（先降维再升维，带残差），训练时冻住主干只更新它。

![Adapter Tuning 结构示意](../using_files/img/lora/img.png)

Adapter 效果不错，但有个很讨厌的毛病：**它是串行插进计算图里的**，推理时必须多走几层小网络，请求并发一高延迟就涨上去了。

于是 **LoRA（Low-Rank Adaptation）** 来了——**既省显存、不占上下文长度，推理时还能直接合并进原权重，做到零额外延迟**。这就是为什么它现在几乎成了微调大模型的默认选项。

---

## 1. LoRA 的核心思想与公式

LoRA 背后有个挺经典的假设：**大模型在下游任务上微调时，真正需要改动的权重增量 $\Delta W$ 其实是“低秩”的（intrinsic rank）**——说白了就是，虽然原权重矩阵 $W_0$ 动不动 4096 × 4096（一千六百多万个参数），但针对某个特定业务微调时，真正起作用的自由度没那么高，用两个又瘦又长的低秩矩阵乘起来就能近似。

做法就是在冻结的原权重 $W_0 \in \mathbb{R}^{d \times k}$ 旁边**并联**一条旁路：先用矩阵 $A \in \mathbb{R}^{r \times k}$ 降到很小的秩 $r$（比如 8、16、32），再用矩阵 $B \in \mathbb{R}^{d \times r}$ 升回 $d$ 维：

$$h = W_0 x + \frac{\alpha}{r} B A x$$

![LoRA 旁路结构](../using_files/img/lora/img_1.png)

算一下参数量就能直观感受有多省（下图按 `200×200`、秩 `r=2` 举例）：

![LoRA 矩阵维度示意](../using_files/img/lora/img_2.png)

如果是 7B 模型里常见的 $d = k = 4096$，设 $r = 8$：
- 全量更新一个矩阵：$4096 \times 4096 \approx 1677\text{ 万}$ 个参数
- LoRA 的 $A + B$：$8 \times (4096 + 4096) = 65{,}536$ 个参数
直接砍掉了 **99.6%**！

## 2. 最容易被追问的 4 个细节

### ① 为什么 $A$ 用高斯/Kaiming 随机初始化，$B$ 必须全 0 初始化？

训练第 0 步刚开始时，我们希望挂上 LoRA 的模型表现**跟原始预训练模型一模一样**，别一上来就乱喷输出把梯度搞炸。$B = 0$ 就能保证初始 $\Delta W = BA = 0$。

那为啥不把 $A$ 和 $B$ 全设成 0？因为如果俩全是 0，反向传播算梯度的时候：
$$\frac{\partial L}{\partial A} \propto B^T (\cdots) = 0, \qquad \frac{\partial L}{\partial B} \propto (\cdots) A^T = 0$$
两边梯度全死在 0 上，谁也更新不动。让 $A$ 随机、$B$ 为 0，第 0 步输出没变，同时 $B$ 的梯度不是 0，第一步更新后 $B$ 就非零了，第二步开始 $A$ 也跟着正常动起来。

### ② `r` 和 `lora_alpha` 怎么配合？

公式里那个缩放因子 $\frac{\alpha}{r}$ 控制旁路输出占多大权重。很多人喜欢把 `lora_alpha` 设成 `r` 的 2 倍（比如 `r=16, alpha=32`），或者跟 `r` 相等（`r=16, alpha=16`）。

这样做的好处是：**以后你想把 `r` 从 8 改成 32 做实验时，只要跟着同步调 `alpha` 保持比值不变，学习率基本不用重调**。一般 `r` 选 `8 / 16 / 32 / 64` 就够，再大性价比通常不高，还容易过拟合。

### ③ LoRA 应该挂在哪些层？

老论文里只挂了 Attention 的 `q_proj`、`v_proj`，主要是省事。后来的大量实验（包括 QLoRA 论文）基本达成共识：**只挂 q/v 有时候拟合不够强，把 Attention（`q_proj, k_proj, v_proj, o_proj`）和 FFN（`gate_proj, up_proj, down_proj`）所有线性层全挂上**，效果通常更稳、更接近全量微调，虽然可训练参数多了一点，但跟基座比还是零头。

### ④ 推理为什么没有额外延迟？

因为旁路是线性的，训完部署前直接把权重加回原矩阵就行：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

加完之后它就是一张普普通通的权重文件，直接扔进 vLLM / SGLang 跑，速度跟没微调的原模型一模一样。如果是多业务共用一个基座（比如租户 A 一套 LoRA、租户 B 一套），也可以不合并，运行时动态挂适配器（vLLM 也支持 multi-LoRA）。

---

## 3. QLoRA 进阶：单张 24G 卡微调更大模型

标准 LoRA 冻住了基座权重，省掉了基座的梯度和优化器状态，但 7B 模型光是 BF16 的基座权重本身还得占 14GB（14B 就要 28GB，24G 卡直接加载不上）。

**QLoRA** 就是把冻结基座再压一刀，靠下面三板斧把显存压到极致：

![QLoRA 工作流程与 7B 显存对比](../using_files/img/diagrams/03_qlora_pipeline.png)

1. **4-bit NormalFloat（NF4）量化**：预训练神经网络的权重分布通常接近正态分布（中间密、两头稀）。普通均匀 `int4` 刻度浪费了一堆区间，**NF4** 按照正态分布的分位点做非均匀量化，让每个量化桶里落下的权重数量差不多，精度损失比 `int4` / `fp4` 小得多。前向计算时再把这一层权重临时反量化成 BF16 算，算完就扔。
2. **双重量化（Double Quantization）**：量化时每块（比如每 64 个权重）都要存一个 FP32 缩放因子，模型大了这些常数也占显存。双重量化干脆把这些缩放因子再量化一遍（到 8-bit），每个参数又能省下大约 0.37 bit，7B 模型差不多能多抠出 300MB~500MB。
3. **分页优化器（Paged Optimizers）**：比如 `paged_adamw_8bit`，利用 CUDA 统一内存机制，平时优化器状态放在显存里，遇到某个超长样本导致显存瞬间飙高时，自动把暂时不用的部分换页到 CPU 内存，防止训练跑一半 OOM 崩掉。

> 一句话注意：QLoRA 训练时基座是 4-bit，但 LoRA 的 $A, B$ 矩阵依然是 BF16/FP16 高精度算。另外如果要把 QLoRA 合并回完整权重导出，最好把 **原始 BF16 基座** 加载出来再 `merge_and_unload()`，不要往 4-bit 量化基座里直接合并，不然容易因为反复量化/反量化掉精度。

---

## 4. 实战代码（QLoRA + TRL `SFTTrainer`）

下面是一个比较干净的 QLoRA 微调模板（支持 Qwen/LLaMA/Mistral 等主流模型，如果显存够直接去掉 `quantization_config` 就是标准 LoRA）：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

model_id = "Qwen/Qwen2.5-7B-Instruct"

# 1. 4-bit NF4 量化配置（做标准 LoRA 时注释掉即可）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # Ampere 及以上显卡（3090/4090/A100）优先用 bf16
)

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model.config.use_cache = False  # 开启 gradient_checkpointing 前必须关掉 cache

# 2. 准备 k-bit 训练并挂上 LoRA
model = prepare_model_for_kbit_training(model)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 3. 训练超参
training_args = TrainingArguments(
    output_dir="./results_qlora",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,     # 等效 batch_size = 4 * 4 = 16
    optim="paged_adamw_8bit",
    learning_rate=2e-4,                # LoRA 常用 1e-4 ~ 2e-4
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.01,
    max_grad_norm=0.3,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    group_by_length=True,
    gradient_checkpointing=True,
    report_to="none",
)

# 4. 启动 SFT（dataset 需提前加载并格式化好）
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer,
    args=training_args,
    dataset_text_field="text",
    max_seq_length=2048,
    packing=False,
)
trainer.train()

# 5. 保存适配器权重（只有几十到几百 MB）
trainer.model.save_pretrained("./lora_adapter")
tokenizer.save_pretrained("./lora_adapter")
```

更完整的实验记录和端到端跑通脚本可以看本目录下的 [`fine_tune/LLM_Fine_Tuning.ipynb`](fine_tune/LLM_Fine_Tuning.ipynb)。

## 5. 实测对比：ChatGLM3-6B LoRA vs 全量微调日志

下面是我之前拿 `chatglm3-6b-base` 在同一份样本上跑的真实日志（配置基本一样，`batch_size=4`、`lr=1e-4`、`nf4`、`cosine`）：

- **LoRA 训练（5 个 epoch，35 步）**：耗时 **48.5 秒**，吞吐 `2.78 samples/s`，最后 loss 降到 `0.0013`：

![ChatGLM3 LoRA 训练日志](../using_files/img/lora/img_8.png)

- **Full Training（2 个 epoch，14 步）**：耗时 **131.7 秒**，吞吐只有 `0.41 samples/s`，差了将近 7 倍速度：

![ChatGLM3 全量训练日志](../using_files/img/lora/img_9.png)

（顺便一提：上面日志里 `loss` 掉到了 `0.001`，说明那份测试数据量极小，已经明显过拟合了，真做业务记得加验证集盯着 `eval_loss` 看。）

### Reference(参考文档)

* [LoRA: Low-Rank Adaptation of Large Language Models（原论文）](https://arxiv.org/abs/2106.09685)
* [QLoRA: Efficient Finetuning of Quantized LLMs（原论文）](https://arxiv.org/abs/2305.14314)
* [模型微调方法总结](https://blog.csdn.net/v_JULY_v/article/details/132116949)
* [Tune简单理解](https://zhuanlan.zhihu.com/p/660721012)
* [微调总结](https://www.zhihu.com/tardis/zm/art/627642632?source_id=1003)
* [chatglm3_6b_finetune](https://github.com/aceliuchanghong/chatglm3_6b_finetune)
* [chatglm3-base-tuning](https://github.com/aceliuchanghong/chatglm3-base-tuning)
* [llm-action](https://github.com/aceliuchanghong/llm-action)
