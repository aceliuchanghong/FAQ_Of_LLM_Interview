# PEFT 进阶操作与避坑指南

之前在 `LLM_Fine_Tuning.md` 里只留了 4 个空问题（怎么合并、怎么保存、loss 为 0 怎么办、微调遇到过哪些坑），这里把这几个工程里最常踩的问题一次补全。

## 1. 训练好的 LoRA 怎么保存、加载和合并？（原 Q1 & Q2）

### 只保存/加载适配器（几十 MB）

训练完调用 `model.save_pretrained("./my_lora")`，目录里通常就只有两个关键文件：`adapter_config.json` 和 `adapter_model.safetensors`，不会再把十几个 G 的基座重复拷贝一遍。

想拿来推理时，先加载原基座，再挂上适配器：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_path = "./my_lora"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()
```

### 合并成独立完整权重（方便扔进 vLLM 部署）

上线时一般不想每次启动都走两步加载，直接调 `merge_and_unload()` 把 $\frac{\alpha}{r}BA$ 加回原权重 $W_0$，导出一个完整模型目录：

```python
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./qwen25-7b-merged", safe_serialization=True)
tokenizer.save_pretrained("./qwen25-7b-merged")
```

> 踩坑提醒：**做 QLoRA 训练完合并时，不要往 4-bit 量化基座里直接 `merge_and_unload()`**！重新用 `torch.bfloat16` 加载一遍原始基座再合并，精度更稳，导出的权重才能直接给 vLLM / AWQ / GPTQ 继续用。

如果想在代码里临时关闭 LoRA 对比一下微调前后的效果，不用重加载模型，直接用上下文管理器：

```python
with model.disable_adapter():
    # 这里跑的就是纯原始基座的输出
    base_out = model.generate(**inputs, max_new_tokens=128)
```

## 2. 单基座挂多个 Adapter 动态切换

比如公司里一个客服基座既要做“售后安抚”，又要做“工单字段抽取”，分别训了两套 LoRA（每套 50MB），线上只需要把 14G 基座加载进显存一次：

```python
model = PeftModel.from_pretrained(base_model, "./lora_service", adapter_name="service")
model.load_adapter("./lora_extract", adapter_name="extract")

# 切换到工单抽取适配器
model.set_adapter("extract")
out1 = model.generate(**inputs)

# 切回客服适配器
model.set_adapter("service")
out2 = model.generate(**inputs)
```

## 3. 扩词表或新增分类头时：`modules_to_save`

平时 LoRA 只改 `target_modules` 里列出来的线性层（比如 `q_proj, k_proj, v_proj...`），其它层全被冻住。

如果你碰到了下面两种情况：
1. 给 Tokenizer 加了新的业务特殊 token，并调用了 `model.resize_token_embeddings(...)`；
2. 做序列分类任务，模型头上的 `score` / `classifier` 分类头是随机新初始化的。

**必须把 `embed_tokens`、`lm_head` 或 `classifier` 加进 `modules_to_save`**，不然这些新层压根没梯度更新，训完了还是随机值：

```python
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    modules_to_save=["embed_tokens", "lm_head"],  # 只有扩了词表才需要加，平时别加（词表层很大）
    task_type="CAUSAL_LM",
)
```

## 4. 训练 `loss` 突然变 `0` 或 `NaN` 怎么排查？（原 Q3）

跑训练最吓人就是日志里突然刷出一排 `loss: 0.0` 或者 `loss: nan`。别慌，按顺序查这 5 个地方基本都能抓出来：

1. **FP16 数值溢出（最常见）**：很多模型（尤其是 Qwen / LLaMA / ChatGLM）在用 `fp16=True` 算反向传播时很容易爆到 `inf/NaN`，loss 跟着变 `0.0` 或 `nan`。只要显卡是 Ampere 架构及更新（3090、4090、A10、A100、H100），**直接关掉 `fp16` 改用 `bf16=True`**，指数范围跟 FP32 一样大，稳太多了。
2. **`labels` 全被掩码成了 `-100`**：做 SFT 只对 assistant 算 loss 时，如果截取长度 `max_seq_length` 设短了，把回复部分截掉了，整条样本的 `labels` 全是 `-100`，`CrossEntropyLoss` 直接吐 `nan` 或 `0`。动手前打印两条样本检查一下 `labels != -100` 的 token 数量是不是大于 0。
3. **学习率太大或没有 warmup**：特别是全量微调误用了 LoRA 的 `2e-4`，头几步梯度直接飞天。先调低学习率、加上 `warmup_ratio=0.03~0.05` 和 `max_grad_norm=0.3~1.0` 梯度裁剪。
4. **`pad_token` 设置不当**：有的模型默认没有 `pad_token`，或者错把 `eos_token` 拿来 pad 后又在 loss mask 里把所有等于 `eos_token` 的位置全挡掉了，结果模型永远学不会停下来。
5. **数据里混了空文本或脏编码**：查一下预处理后有没有长度为 0 的样本。

## 5. 微调常见踩坑清单（原 Q4）

- **`use_cache=True` 和 `gradient_checkpointing=True` 冲突**：训练时必须把 `model.config.use_cache = False`，推理解码时再改回 `True`。
- **模型下载/缓存路径管理**：磁盘根目录空间往往很小，别让 HuggingFace 默认全塞进 `~/.cache/`。像以前在 Colab 上转存云盘或本地指定目录时，记得传 `cache_dir` 或设环境变量 `HF_HOME`：

```python
from transformers import AutoTokenizer

base_model = "mistralai/Mistral-7B-v0.1"
cache_dir = "/data/hf_cache"  # 换成你空间大的盘
tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, cache_dir=cache_dir)
```

```bash
# 下载大权重前先确认装了 git lfs 或直接用 huggingface-cli
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir /data/models/qwen2.5-7b
```

- **训练和推理的 Prompt 模板不一致**：这是最容易让人怀疑人生的 bug。微调后直接拿 `trainer` 里 formatting 好的字符串打印一条出来，跟推理脚本喂给 `tokenizer` 的字符串逐字符比对一遍（特别是换行、空格和 `<|im_end|>` 结束符）。
- **验证集 loss 飙升还在继续跑**：别迷信多跑几个 epoch，SFT 一般 1~3 轮就够了，小数据集甚至 1 轮多就开始过拟合。

### Reference(参考文档)

* [Mistral-7B 实际微调指南](https://gathnex.medium.com/mistral-7b-fine-tuning-a-step-by-step-guide-52122cdbeca8)
* [chatglm3_6b_finetune](https://github.com/aceliuchanghong/chatglm3_6b_finetune)
* [chatglm3-base-tuning](https://github.com/aceliuchanghong/chatglm3-base-tuning)
* [ChatGLM3 微调讨论区](https://github.com/THUDM/ChatGLM3/discussions/253)
* [HuggingFace PEFT 官方文档](https://huggingface.co/docs/peft/index)
