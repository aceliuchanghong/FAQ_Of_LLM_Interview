# 01 机器学习与深度学习基础

这一章放的是大模型之前最底层的地基内容。如果你刚接触算法或者想快速过一遍概念，建议按下面的顺序看，后面的 Transformer、微调和强化学习都会默认你会这里的名词。

## 学习顺序

1. **[传统机器学习-聚类与分类](传统机器学习-聚类与分类.md)**
   先从不带神经网络的经典方法看起：K-means 聚类、层次聚类、决策树、SVM、随机森林，再补一段工业界表格数据最常用的 GBDT / XGBoost / LightGBM 对比。
2. **[PyTorch入门与张量操作](PyTorch入门与张量操作.md)**
   熟悉 Tensor 形状变换、Embedding、优化器（SGD / AdamW）、梯度下降和损失函数，以及怎么写一个完整的训练循环。
3. **[PyTorch搭建神经网络](PyTorch搭建神经网络.md)**
   用 MNIST 手写数字分类把“定义网络 → 加载数据 → 前向 → 反向传播 → 评估”整套流程跑通。
4. **[CNN卷积神经网络基础](CNN卷积神经网络基础.md)**
   看懂卷积核、通道数、stride、padding、池化和感受野，这是后面看视觉编码器/多模态的基础。
5. **[YOLO目标检测实战](YOLO目标检测实战.md)**
   实际印章检测的微调流程，从数据集目录、YAML 配置到训练和推理。
6. **[RNN循环神经网络基础](RNN循环神经网络基础.md)**
   理解为什么处理文本/时序不能只靠普通全连接网络，RNN 怎么传隐藏状态，以及 LSTM/GRU 缓解了什么问题、又为什么会被 Transformer 取代。
7. **[TensorFlow简介](TensorFlow简介.md)**
   简单的 Keras API 入门对比，知道和 PyTorch 的主要差别（动态图 vs 静态图）就行，现在做大模型基本都用 PyTorch。

## 配套代码

仓库里的 [`../pytorch/`](../pytorch/readme.md) 目录保留了早期的练手代码和样例数据：
- `pytorch/1-linear_regression/gd.py`：手写梯度下降线性回归
- `pytorch/5-cnn/`：CNN 卷积测试脚本
- `pytorch/6-text_cls/`：文本分类数据与提示词
- `pytorch/transformer/`：手写 Transformer 完整代码（对应下一章）
