# 经典语言模型：GPT、BERT、T5

Transformer 出来之后，大家发现其实不一定非得把 Encoder 和 Decoder 绑在一起用。于是很快就分出了三条路线：只留 Encoder（BERT）、只留 Decoder（GPT）、俩都留着但把所有任务统一成文本到文本（T5）。

![三大 Transformer 架构路线与注意力掩码对比](../using_files/img/diagrams/02_llm_architecture_comparison.png)

## 1. GPT（Decoder-only）

**GPT** 全称 *Generative Pre-trained Transformer*（生成式预训练 Transformer）。代码手写实现可以直接看 [PyTorch从0开始编写Transformer](PyTorch从0开始编写Transformer.md)。

大白话拆开三个词：
- **G（Generative，生成式）**：你可以先粗暴地把 AI 当成初中数学的一次函数，只不过参数从两个变成了几百亿个：
  `y = (w1 * x1 + w2 * x2 + w3 * x3 + ...) + b`
  `x` 是你输入的上下文，`w` 和 `b` 是模型学到的参数。每次预测下一个词，其实就是算完函数输出哪个词概率最高。
- **P（Pre-trained，预训练）**：就是拿海量的互联网文本，让模型不断猜下一个词，慢慢把 `w1, w2...` 和 `b` 学出来，总结出语言规律和世界知识。
- **T（Transformer）**：用的是原版 Transformer 里的 **Decoder** 部分，核心是带因果掩码的自注意力（Causal Self-Attention）——每个词只能看自己和前面的词，看不到后面。

## 2. BERT（Encoder-only）

**BERT** 是 Google 2018 年提出来的，全称 *Bidirectional Encoder Representations from Transformers*。

- **双向编码**：和 GPT 只能看左边的词不同，BERT 去掉了因果掩码，预测一个被盖住的词（`[MASK]`）时可以**同时看左右上下文**。所以它理解一句话的语义特别强，以前做分类、实体识别、情感分析、现在 RAG 里训练向量模型（Embedding / Reranker）都还是这条路线。
- **核心结构**：就是把 Transformer 的 Encoder 叠 $N$ 层。

```text
[Input Tokens]
     ↓
[Token Embeddings + Segment Embeddings + Position Embeddings]
     ↓
[Transformer Encoder × N 层]
     ↓
[Pooled Output ([CLS]), Sequence Output]
```

- **输入表示**：BERT 最多接两句话拼一起，所以除了词向量和位置向量，还多加了一个区分“这是第一句还是第二句”的 Segment Embedding：

```python
input_embedding = TokenEmbedding + SegmentEmbedding + PositionEmbedding
```

举个例子，输入是 `[CLS] I love NLP [SEP] It is amazing [SEP]`：
- `[CLS], I, love, NLP, [SEP]` 属于句子 A → `segment_id = 0`
- `It, is, amazing, [SEP]` 属于句子 B → `segment_id = 1`
- 对应的 `segment_ids = [0, 0, 0, 0, 0, 1, 1, 1, 1]`，查表拿到向量后直接加进去。

## 3. T5（Encoder-Decoder）

**T5** 全称 *Text-to-Text Transfer Transformer*，核心想法特别省心：不管是翻译、摘要、问答还是分类，**统统当成“输入一段文本，输出一段文本”**，不用给每个任务单独换分类头。

| 方面 | 标准 Transformer | T5 |
| :--- | :--- | :--- |
| 任务范式 | 序列到序列，偏向特定任务 | 文本到文本，统一框架 |
| 位置编码 | 正弦余弦绝对位置编码 | 相对位置编码偏置 |
| LayerNorm | Post-LN | Pre-LN（实际去除了均值和 bias） |
| 训练方式 | 监督训练（如机器翻译） | 预训练（Span Corruption 挖空）+ 微调 |
| 输出层 | 生成序列，分类等任务需另加头 | 统一直接生成目标文本 |
| 灵活性 | 改任务经常要动结构 | 改前缀提示就能切换任务 |

比如同样处理“英翻法”和“情感分类”：
- 标准 Transformer：翻译直接用，分类通常得在后面接个分类头。
- T5：翻译输入 `"translate to French: ..."`，分类输入 `"sentiment: ..."`，模型直接吐出 `"positive"` 或法语译文。

这个统一思路其实和 CV 里的 YOLO 挺像的：一份骨干结构通吃一类问题，通过前缀（类比任务提示）引导模型干不同的活。

## 4. 两个常见追问

### 为什么现在的主流大模型几乎都选 Decoder-only？

明明早期 Encoder-Decoder 在翻译/微调任务上成绩不错，为什么到 GPT-3、LLaMA、Qwen、DeepSeek 这代几乎清一色变成了 Decoder-only？主要有四个很实际的原因：

1. **训练效率更高，不容易出现低秩瓶颈**：双向注意力的矩阵在理论上更容易出现低秩倾向；而因果掩码（Causal Mask）是一个下三角矩阵，对角线非零，天然是满秩的，表达能力更强。而且算一个长度 $N$ 的序列，Decoder-only 所有 token 位置都能同时贡献一次“预测下一个词”的梯度，比 BERT 只遮 15% 的词来学效率高很多。
2. **零样本/少样本泛化更顺手**：多轮对话、续写、In-Context Learning（给几个例子直接照着做）天生就是“根据前文预测后文”，不用微调就能用。
3. **工程和推理更省心**：架构极简，做 KV Cache 前缀复用（比如多轮对话共享 System Prompt）天然对齐，不用像 Encoder-Decoder 那样同时维护 Encoder 输出、Self-Attention Cache 和 Cross-Attention Cache 两套东西。
4. **Scaling Law 友好**：同样算力预算下，参数全堆在一套 Decoder 里比一分为二拆给 Encoder 和 Decoder 更容易把模型做大。

### Prefix LM 和 Causal LM 有什么区别？

- **Causal LM（因果语言模型）**：标准单向，每个词只能看自己和前面。GPT、LLaMA、Qwen 都是。
- **Prefix LM（前缀语言模型）**：你可以理解为把 Encoder-Decoder 揉进同一套权重里——对输入前缀部分（Prefix）开**双向注意力**，让模型充分读懂问题；到了生成回复的部分再切换成**单向因果掩码**（早期的 ChatGLM-1/2、UniLM 用过）。后来大家发现大规模预训练下纯 Causal LM 已经足够强，加上 Prefix LM 对多轮对话的 KV 复用和训练工程不够友好，现在也用得少了。