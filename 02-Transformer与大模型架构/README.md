# 02 Transformer 与大模型架构

看懂 Transformer，后面学微调、分布式训练、KV Cache 推理优化和 RLHF 才不会云里雾里。这一章从经典论文结构出发，先动手看一遍 PyTorch 实现，再看清楚为什么现在的主流开源模型（LLaMA、Qwen、DeepSeek 等）都长得和当年论文不太一样了。

## 学习顺序

1. **[Transformer模型结构](Transformer模型结构.md)**
   把 Encoder/Decoder、Self-Attention、多头注意力、位置编码、残差连接、LayerNorm、Masked Attention、FFN 和梯度消失/爆炸逐个拆开看懂。
2. **[PyTorch从0开始编写Transformer](PyTorch从0开始编写Transformer.md)**
   不调用现成大模型库，直接用 PyTorch 写出 `Attention`、`MHA`、`TransformerBlock`、训练和推理脚本，对应代码在 [`../pytorch/transformer/`](../pytorch/transformer/readme.md)。
3. **[经典语言模型-GPT_BERT_T5](经典语言模型-GPT_BERT_T5.md)**
   搞清楚 Encoder-only、Decoder-only、Encoder-Decoder 三条路线有什么差别，以及为什么今天大家基本都押注 Decoder-only。
4. **[现代大模型核心机制与演进](现代大模型核心机制与演进.md)**
   从老版 Transformer 到现代 LLM 到底改了哪几块：BPE 分词、RoPE 旋转位置编码、MHA→MQA→GQA→MLA、稀疏注意力、RMSNorm、SwiGLU、MoE 混合专家和负载均衡，最后顺便聊聊生成“复读机”问题怎么治。

## 配套资料

- 原始论文 PDF（已在仓库里）：[`../using_files/paper/attention_is_all_you_need.pdf`](../using_files/paper/attention_is_all_you_need.pdf)
- 手写可运行代码目录：[`../pytorch/transformer/`](../pytorch/transformer/readme.md)
