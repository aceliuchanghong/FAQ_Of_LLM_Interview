# DeepSpeed 原理与实战

## 1. DDP 的浪费在哪里？

上一篇讲了 DDP：4 张卡同时训一个 7B 模型，每张卡确实只处理了 1/4 的数据，但 **每张卡的显存里依然老老实实各存了一整份模型权重（14G）、梯度（14G）和 AdamW 优化器状态（84G）**！

4 张卡把同样的状态存了 4 遍，纯属浪费。**DeepSpeed**（微软开源）里最出名的 **ZeRO（Zero Redundancy Optimizer，零冗余优化器）** 干的就是一件事：**把这些重复状态切开分摊到每张卡上，谁要用谁再去拉，本质上是“用一点通信换大量显存”**。

除了 ZeRO，DeepSpeed 还带了 Pipeline 流水线引擎、Sparse Attention 和混合精度管理等组件。

## 2. ZeRO Stage 1 / 2 / 3 到底切了什么？

![DeepSpeed ZeRO 显存切分原理](../using_files/img/diagrams/04_deepspeed_zero.png)

假设有 $N_d$ 张卡（图里 $N_d = 4$），模型参数量是 $\Psi$，混合精度 AdamW 总静态显存为 $16\Psi$：

- **ZeRO-1（切优化器状态 $P_{os}$）**：
  每张卡只保存 $1/N_d$ 的 FP32 主权重备份和 AdamW 一二阶动量。前向反向算完梯度后，大家只更新各自负责的那一份参数，再把新权重广播同步。
  - 单卡显存：$4\Psi + \frac{12\Psi}{N_d}$（4 卡时 7B 约从 112G 降到 **49G**）。
  - 通信开销：**几乎和 DDP 一样**，不拖慢速度。
- **ZeRO-2（切优化器状态 + 梯度 $P_{os+g}$）**：
  顺手把梯度也切了。每张卡算完自己那批数据的梯度，用 `ReduceScatter` 直接把别人的梯度发过去累加，自己只留负责更新的那 $1/N_d$ 梯度。
  - 单卡显存：$2\Psi + \frac{14\Psi}{N_d}$（4 卡时 7B 降到 **38.5G**）。
  - 通信开销：**也和 DDP 差不多**。**日常多卡微调 7B/14B 最推荐从 ZeRO-2 起步，性价比最高。**
- **ZeRO-3（连模型权重也切 $P_{os+g+p}$）**：
  真正做到“零冗余”，每张卡平时只存 $1/N_d$ 的模型权重。每次前向或反向要算到某一层时，临时用 `AllGather` 从别的卡把那一层的完整权重拉过来算，算完立刻释放。
  - 单卡显存：$\frac{16\Psi}{N_d}$（4 卡时 7B 静态只要 **28G**；卡越多每卡越省）。
  - 通信开销：多了不少权重拉取通信，通常比 DDP/ZeRO-2 **慢 1.3~1.5 倍左右**（卡间没 NVLink 会更慢）。

## 3. 显存还不够怎么办？ZeRO-Offload / ZeRO-Infinity

要是连 ZeRO-3 都爆显存（比如几张 24G 卡硬训 14B/32B 全量），DeepSpeed 还能把优化器状态甚至模型权重**卸载（Offload）到 CPU 内存**（ZeRO-Offload），或者进一步卸到 **NVMe 固态硬盘**（ZeRO-Infinity）。

话得说在前头：**Offload 能让你“跑得起来”，但跑得是真的慢**——PCIe 带宽跟显卡 HBM 显存带宽差着好几十倍，每步更新参数都要在 CPU 和 GPU 之间搬数据，吞吐能掉几倍。所以能上显卡解决就别 offload，真没卡了再拿它救命。

## 4. 实战配置文件（直接抄作业）

### 常用 `ds_config_zero2.json`（推荐起步）

```json
{
  "bf16": {
    "enabled": "auto"
  },
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "allgather_bucket_size": 2e8,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 2e8,
    "contiguous_gradients": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": "auto",
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

如果卡不够，可以在 `zero_optimization` 里加上 CPU offload（记得把优化器也留出内存）：
```json
"offload_optimizer": {
  "device": "cpu",
  "pin_memory": true
}
```

### `ds_config_zero3.json`（超大模型/显存吃紧）

```json
{
  "bf16": {
    "enabled": "auto"
  },
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": "auto",
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

> 特别盯紧那一行：**`"stage3_gather_16bit_weights_on_model_save": true`**！不然 ZeRO-3 保存完的权重是按卡碎成一堆分片的，拿去推理或者用 HuggingFace 直接 `from_pretrained` 会报错（万一当时忘开了，也能事后跑 DeepSpeed 自带的 `zero_to_fp32.py` 脚本拼回来）。

## 5. 两种常见接入方式

### 方式 A：接 HuggingFace `Trainer`（最省事）

只要把 `ds_config_zero2.json` 路径填进 `TrainingArguments` 就完事了，注意配置里的 `"auto"` 字段会自动从 `TrainingArguments` 读取：

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    bf16=True,
    deepspeed="ds_config_zero2.json",  # 直接挂载配置文件
)
```

启动命令（二选一）：
```bash
deepspeed --num_gpus=4 train.py
# 或者用 torchrun
torchrun --nproc_per_node=4 train.py
```

### 方式 B：原生 PyTorch 接入（整合自原 `Pytorch&DeepSpeed.md`）

不用 HF `Trainer` 时，直接调用 `deepspeed.initialize` 包装模型和优化器，把原本的 `loss.backward()` / `optimizer.step()` 换成 `model_engine` 的方法即可：

```python
import torch
import deepspeed

model = YourModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# 用 DeepSpeed Engine 包装模型、优化器（不要填 "auto"，这里需要写死数值或用 ds_config dict）
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    config="ds_config_manual.json",
)

for data, labels in dataloader:
    data = data.to(model_engine.local_rank)
    labels = labels.to(model_engine.local_rank)
    outputs = model_engine(data)
    loss = compute_loss(outputs, labels)

    # 由 DeepSpeed 接管梯度同步、缩放、累积与更新
    model_engine.backward(loss)
    model_engine.step()
```

### Reference(参考文档)

* [DeepSpeed 官方文档](https://www.deepspeed.ai/)
* [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
* [HuggingFace Transformers DeepSpeed 集成指南](https://huggingface.co/docs/transformers/main_classes/deepspeed)
