# 04 分布式训练篇

单张 24G 或 80G 显卡训大模型，很快就会撞上两堵墙：**要么显存爆了装不下（OOM），要么跑一个 epoch 要等好几天**。这一章之前全是 0 字节空文件，现在按从底层的并行思路到上层开箱工具的顺序一次补齐。

## 怎么选型（一张表快速定位）

| 你的场景 | 推荐方案 | 对应文档 |
| :--- | :--- | :--- |
| 单机多卡，单卡能放下模型和状态（如 LoRA / 小模型） | 原生 `DDP` 或 `Accelerate` | [分布式训练与环境配置](分布式训练与环境配置.md) |
| 多卡全量微调 7B/14B，单卡放不下优化器状态 | `DeepSpeed ZeRO-2` | [DeepSpeed原理与实战](DeepSpeed原理与实战.md) |
| 显存依然炸了（比如 32B/72B 或卡小） | `DeepSpeed ZeRO-3`（必要时加 CPU Offload） | [DeepSpeed原理与实战](DeepSpeed原理与实战.md) |
| 想一份代码无缝切换单卡 / DDP / DeepSpeed | `HuggingFace Accelerate` | [Accelerate使用进阶](Accelerate使用进阶.md) |
| 百亿~千亿级从零预训练（多机百卡/千卡） | 3D 并行（DP/ZeRO + TP + PP，如 Megatron-LM） | [分布式训练与环境配置](分布式训练与环境配置.md) |

## 学习顺序

1. **[分布式训练与环境配置](分布式训练与环境配置.md)**：算清显存账、DP vs DDP vs TP vs PP、集合通信（AllReduce 等）、环境查看与 `torchrun` 启动、NCCL 排查。
2. **[DeepSpeed原理与实战](DeepSpeed原理与实战.md)**：ZeRO Stage 1/2/3 到底切了什么、Offload 代价、带注释的 JSON 配置以及纯 PyTorch / HuggingFace `Trainer` 两种接法（整合了原 `pytorch/Pytorch&DeepSpeed.md`）。
3. **[Accelerate使用进阶](Accelerate使用进阶.md)**：5 行代码改造原生 PyTorch 训练循环、`gather_for_metrics` 和多卡踩坑清单。
