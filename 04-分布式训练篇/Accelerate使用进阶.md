# Accelerate 使用进阶

## 1. 为什么用 Accelerate？

原生写 PyTorch 多卡训练其实挺繁琐的：要手动初始化进程组、给 DataLoader 配 `DistributedSampler`、算 `local_rank`、处理 `.to(device)`、加 `GradScaler`、保存时还得取 `model.module`。更烦的是，今天在单卡 4090 上调试，明天搬到 8 卡 A100 上换 DeepSpeed ZeRO-2，代码又得重写一轮。

HuggingFace 的 **Accelerate** 干的事特别纯粹：**只让你往原生 PyTorch 训练循环里加 4~5 行代码，底层到底是单卡、DDP、DeepSpeed ZeRO 还是 FSDP，全靠外部一个 YAML 配置文件和 `accelerate launch` 来切**。

## 2. 核心改造对比（5 行搞定）

下面把标准 PyTorch 循环改造成兼容单卡 / 多卡 / 混合精度 / DeepSpeed 的通用版本：

```python
import torch
from accelerate import Accelerator

# 1. 初始化 Accelerator（可指定混合精度与梯度累积步数）
accelerator = Accelerator(
    mixed_precision="bf16",
    gradient_accumulation_steps=4,
)

model = YourModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
train_loader, eval_loader = get_dataloaders()

# 2. 一次性交给 prepare 接管（自动处理 device、DDP 包装、DistributedSampler 等）
model, optimizer, train_loader, eval_loader = accelerator.prepare(
    model, optimizer, train_loader, eval_loader
)

for epoch in range(3):
    model.train()
    for batch in train_loader:
        # 3. 自动处理梯度累积时的 no_sync（减少不必要的跨卡梯度同步）
        with accelerator.accumulate(model):
            outputs = model(**batch)
            loss = outputs.loss
            # 4. 替代 loss.backward()
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()

    # 5. 只在主进程打印和保存
    if accelerator.is_main_process:
        accelerator.print(f"Epoch {epoch} done, loss={loss.item():.4f}")

# 保存完整权重（先等所有进程到齐，再解包拿原始模型）
accelerator.wait_for_everyone()
unwrapped_model = accelerator.unwrap_model(model)
accelerator.save_model(unwrapped_model, "./saved_model")
```

你会发现连 `.cuda()` / `.to(device)` 都不用手写了，`prepare()` 处理过的 `dataloader` 会自动把 batch 搬到对应那张卡上。

## 3. 几个进阶常用 API

- **验证阶段汇总指标：`gather_for_metrics()`**
  多卡评估时每张卡只算了自己那一份验证集。如果直接自己做平均，遇到总样本数不能被卡数整除时，`DistributedSampler` 会在末尾补重复样本，导致评估指标不准。用 `accelerator.gather_for_metrics((preds, labels))` 会自动把多卡结果拼起来并**裁掉补齐的重复样本**。
- **`accelerator.print(...)`**：等价于加了 `if accelerator.is_main_process: print(...)`，终端不会 8 张卡刷屏打 8 遍。
- **`accelerator.save_state("./ckpt")` / `load_state("./ckpt")`**：保存完整断点状态（模型、优化器、学习率调度器、随机数种子），机器重启后可以直接续训。
- **日志上报**：初始化时传 `log_with="wandb"`（或 `"tensorboard"`），配合 `accelerator.init_trackers(...)` 和 `accelerator.log(...)`，默认只在主进程上传。

## 4. 配置文件与 `accelerate launch`

第一次用可以交互式跑一遍：
```bash
accelerate config
```

它会在 `~/.cache/huggingface/accelerate/default_config.yaml` 生成一个配置。你也可以直接写进项目里，用 `--config_file` 指定，方便版本管理：

### 示例 1：单机 4 卡 DDP（`accel_ddp.yaml`）

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_processes: 4
mixed_precision: bf16
machine_rank: 0
num_machines: 1
```

### 示例 2：接 DeepSpeed ZeRO-2（`accel_ds_zero2.yaml`）

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
num_processes: 4
mixed_precision: bf16
deepspeed_config:
  deepspeed_config_file: ./ds_config_zero2.json
  zero3_init_flag: false
```

启动命令：
```bash
accelerate launch --config_file accel_ddp.yaml train.py
# 或者临时指定卡
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 --mixed_precision=bf16 train.py
```

## 5. 常见踩坑

1. **`wait_for_everyone()` 卡死**：最常见原因是在 `if accelerator.is_main_process:` 分支**外面**有条件分支，导致主进程进去了、其他卡没进去，两边永远互相干等。检查一下所有集合通信/同步调用是不是在所有进程都会走到的路径上。
2. **用 DeepSpeed 时保存权重**：`accelerator.unwrap_model(model)` 对 ZeRO-3 拿不到完整权重，要配合 `get_state_dict(model)` 或者直接在 `ds_config` 里开 `stage3_gather_16bit_weights_on_model_save: true`。
3. **用了 `lr_scheduler` 步数不对**：如果把 `lr_scheduler` 也传进了 `accelerator.prepare()`，并且开了梯度累积，Accelerate 会按**多卡 + 累积**后的规则调 `step()`，注意算 `total_training_steps` 时别算错倍数。

### Reference(参考文档)

* [HuggingFace Accelerate 官方文档](https://huggingface.co/docs/accelerate/index)
* [Accelerate 配合 DeepSpeed 使用指南](https://huggingface.co/docs/accelerate/usage_guides/deepspeed)
