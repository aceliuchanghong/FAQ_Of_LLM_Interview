# Transformer 模型结构

如果你刚从 RNN/CNN 过来，看 Transformer 最容易卡在两个地方：一是“为什么扔掉循环还能读懂顺序？”，二是“Q、K、V 这三个矩阵到底在干嘛？”。下面按结构从外到里拆开看，尽量不堆空话。

## 1. 整体结构长什么样

![Transformer 整体结构图](../using_files/img/transformer/d4e71cf9dbc29549dc93408bc7a4fcf.png)

论文原版 Transformer 的左半边是 **Encoder（编码器）**，右半边是 **Decoder（解码器）**，各自堆了 6 层（图里的 `N=6`）。

- **Encoder 每一层有 2 个子层**：
  1. 多头自注意力（Multi-Head Self-Attention）
  2. 全连接前馈网络（Feed Forward Network，FFN）
  每个子层外面都套着**残差连接（Residual Connection）+ 层归一化（LayerNorm）**。
- **Decoder 每一层有 3 个子层**：
  1. 带掩码的多头自注意力（Masked Multi-Head Self-Attention）——生成第 `i` 个词时不能偷看后面
  2. 交叉注意力（Cross-Attention）——拿着上一层 Decoder 输出的 Q，去查 Encoder 输出的 K 和 V
  3. 全连接前馈网络（FFN）

说白了，Encoder 负责把输入整句读懂、压成一组带上下文信息的向量；Decoder 一边看自己已经吐出来的半句话，一边回头查 Encoder 编码好的原文，一个词一个词往外生成。

- 优点：能处理输入输出长度不同的任务（比如翻译、摘要），而且训练时整句可以并行算，比 RNN 快得多。
- 缺点：标准自注意力的计算量和显存随序列长度平方增长（$O(N^2)$），长文本很吃力。

![Attention 示意](../using_files/img/transformer/img.png)

## 2. 注意力机制与 Q、K、V

核心公式就这一行：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中：
- $Q = XW_Q$（Query，查询）：当前这个词“想找什么信息”
- $K = XW_K$（Key，键）：句子里每个词“挂出来的标签是什么”
- $V = XW_V$（Value，值）：每个词“实际携带的内容”

训练说白了就是在学 $W_Q$、$W_K$、$W_V$ 这几个权重矩阵。

### 为什么要除以 $\sqrt{d_k}$？

向量维度 $d_k$ 一大，点积 $QK^T$ 的数值方差也会跟着变大（假设向量各分量均值 0、方差 1，点积方差差不多就是 $d_k$）。数值太大或太小直接扔进 `softmax`，输出就会接近 `[0, 0, 1, 0]` 这种极端的 one-hot 分布，而 `softmax` 在两端梯度几乎是 0，网络根本训不动。除以 $\sqrt{d_k}$ 就是把方差重新拉回 1 附近，稳住梯度。

### 为什么 Q 和 K 要用不同的权重矩阵？

如果 Q 和 K 用同一个矩阵算（直接 $X W W^T X^T$），得到的注意力得分矩阵一定是对称的——“词 A 关注词 B 的程度”强制等于“词 B 关注词 A 的程度”。但语言里哪有这么对称的关系？比如代词“它”高度关注前面的名词“苹果”，反过来“苹果”不一定只盯着“它”。用不同的 $W_Q$、$W_K$ 既打破了对称性，也提升了模型拟合能力。

![QKV 矩阵变换](../using_files/img/transformer/img_4.png)

![QKV 计算示意图](../using_files/img/transformer/img_8.png)

## 3. 为什么要用多头注意力（Multi-Head Attention）

单头注意力只做一次打分，相当于只从一种角度看句子。如果“它”既要知道指代谁，又要注意语法搭配，一个头容易顾此失彼。

多头注意力把总维度拆成 $h$ 份（比如 $d_{\text{model}}=512$，拆成 8 个头，每个头 $d_k=64$），各自用独立的 $W_Q^i, W_K^i, W_V^i$ 去算注意力，最后拼回 512 维再过一次线性层 $W_O$：

1. 不同头可以各自关注不同的子空间（有的盯指代，有的盯局部语序，有的盯语义搭配）；
2. 整体矩阵大小基本没变，拆开后正好还能充分利用 GPU 的并行计算。

![多头注意力结构](../using_files/img/transformer/img_3.png)

## 4. 为什么要加位置编码（Positional Encoding）

Self-Attention 本身只算两两相似度，跟词的位置顺序没关系——你把句子里的词打乱顺序，只要不加位置信息，算出来的权重和输出集合是一样的。

但语言里“我打他”和“他打我”意思完全反过来。所以论文里在输入 Embedding 上直接**相加**一个同维度的位置向量（正弦/余弦函数生成，偶数维 `sin`、奇数维 `cos`）。现在的大模型大多换成了相对位置编码 RoPE，具体原理放在[现代大模型核心机制与演进](现代大模型核心机制与演进.md)里细讲。

![位置编码示意](../using_files/img/transformer/img_1.png)

## 5. 残差连接和 LayerNorm 到底解决什么问题

### 残差连接（Residual Connection）

做法就是在每个子层外面拉一根“近路”，把输入直接加到输出上：$y = x + F(x)$。

> 这里很容易搞混：残差连接解决的主要是深层网络的**退化问题**（层数叠太深时，梯度回传越来越弱，网络连恒等映射都学不好，导致**训练集**误差都降不下来甚至变高），**并不是**解决过拟合。过拟合是训练集好、测试集差，退化是连训练集都训不好。

从求导看，$\frac{\partial y}{\partial x} = 1 + \frac{\partial F(x)}{\partial x}$，多出来的这个 `1` 给梯度修了一条直通车，不容易消失，深层网络才能稳稳训起来。

![残差连接示意](../using_files/img/PyTorch/img_12.png)

### LayerNorm（层归一化）——以及为什么不用 BatchNorm？

LayerNorm 对**单个样本**自己在特征维度上做归一化，让均值接近 0、方差接近 1，能加快收敛、稳住数值分布。

![LayerNorm 示意](../using_files/img/transformer/img_5.png)

NLP 里很少用 CV 常见的 BatchNorm，原因很实在：
1. 句子长短不一，一个 batch 里往往有很多 `<PAD>` 补零，按 batch 维度跨样本统计均值方差会被 padding 和短句干扰；
2. 推理时如果 batch size = 1（单条请求），BN 只能依赖训练时攒下的滑动均值方差，而长短分布一变就容易偏。LN 只看当前这一个 token 自己的特征向量，不管 batch 多大、句子多长都一样稳。

顺便提一句位置差异：原版论文是 **Post-LN**（先加残差再 LN），深层很难训，容易梯度炸掉，必须靠很精细的 Warmup 撑着；现在 GPT/LLaMA/Qwen 基本都改成了 **Pre-LN**（先进 LN，再算注意力/FFN，最后加残差），训练稳多了。

## 6. Masked Attention 与 Encoder-Decoder 交互

- **为什么 Decoder 要加 Mask（掩码）？**
  训练时为了并行，会把整句目标答案一次全喂给 Decoder。如果不遮住后面的词，预测第 `i` 个词时模型直接就偷看到第 `i+1` 个词了，那训练就没意义了。做法是在 `softmax` 之前把右上角（未来位置）的得分填成 $-\infty$，过完 `softmax` 概率就变成 `0`。
- **Encoder 和 Decoder 怎么交互？**
  通过 Decoder 里的 **Cross-Attention**：Q 来自上一层 Decoder 的输出，K 和 V 来自 Encoder 最后一层的输出。这样 Decoder 每生成一个目标词，都能去源句子里“翻查”最相关的部分。

## 7. 前馈网络（FFN）与激活函数

注意力层负责“词和词之间互通信息”，紧跟着的 FFN 则对每个位置的向量单独做一次非线性变换（通常先把维度放大 4 倍，过激活函数，再压回 $d_{\text{model}}$）：

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

![FFN 结构](../using_files/img/transformer/img_6.png)

如果没有激活函数，堆一百层线性层本质上还是一个线性矩阵乘法，拟合不了复杂关系。常见的激活函数有：
- **ReLU**：`max(0, x)`，简单计算快，但负数区直接归零，容易出现神经元“死掉”。
- **GELU**：高斯误差线性单元，在 0 附近更平滑，BERT/GPT-2 时代常用。
- **Swish / SiLU**：$x \cdot \sigma(x)$，自门控平滑曲线，现在 LLaMA/Qwen 里常用的 SwiGLU 就是基于它的。

![激活函数对比](../using_files/img/transformer/img_7.png)

## 8. 几个常拿来对比的概念

### Transformer 和传统序列模型（RNN/CNN）差在哪？

传统 seq2seq 主要靠 RNN 一步步滚或者靠 CNN 滑动窗口，长距离信息要传很多跳，而且 RNN 没法整句并行。Transformer 直接用注意力让任意两个词“一步直达”，彻底丢掉了循环和卷积。

![CNN 与 Transformer 区别](../using_files/img/transformer/img_9.png)

### 梯度消失和梯度爆炸

层数深、或者激活函数本身导数就小（比如 `sigmoid` 最大导数才 `0.25`），反向传播连乘下来很容易变成 `0`（梯度消失，底层参数几乎不更新）。反之，权重初始化太大或者没有归一化，连乘就容易飙到 `inf/NaN`（梯度爆炸）。Transformer 里靠残差连接、LayerNorm/RMSNorm、合理初始化、Scaled Dot-Product 和梯度裁剪（Gradient Clipping）把这俩问题按住了。

### Reference(参考文档)

* [Transformer解析1](https://blog.csdn.net/weixin_45965387/article/details/130470040)
* [Transformer解析2](https://zhuanlan.zhihu.com/p/657268039)
* [朋友的面试总结](https://docs.google.com/document/d/1LP4eZdxo_ovhB6CnfFqi8Ufys1MqEh9ubxDyeNk58hw/edit)
* [github其他人面试问题库](https://github.com/aceliuchanghong/others_interview_notes)
* [LLMs面试常见问题](https://zhuanlan.zhihu.com/p/659042194)
