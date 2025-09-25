![image-20250916115418175](./images/image-20250916115418175.png)

###### 词向量与相似度计算

- 在 LLM（大语言模型）中，**Embedding（嵌入）** 指的是将文本（如单词、子词、句子）转化为**低维、稠密的数值向量**的过程，以及最终得到的这个向量本身。其核心目的是让模型能 “理解” 文本的语义 —— 使语义相近的文本，在向量空间中距离更近，为后续的生成、理解等任务提供可计算的 “语义载体”。
- 区分token和词向量：token 一般是离散的文本单元（如单词、子词 ），而词向量是具有固定维度的数值向量（比如 300 维、768 维等 ），token 对应的词向量承载了该 token 的语义等信息。
- 由词向量的定义，语义相似的两个词对应的词向量的点积应该大于0，而语义不相似的词向量点积应该小于0。可以用点积来计算词之间的相似度：

$$
v \cdot w = \sum_{i}v_iw_i
$$

###### 位置编码

根据序列中 token 的相对位置对其进行编码，再将位置编码直接加到词向量编码中。
$$
PE(pos, 2i) = \sin\left(pos / 10000^{2i / d_{\text{model}}}\right) \\
PE(pos, 2i + 1) = \cos\left(pos / 10000^{2i / d_{\text{model}}}\right)
$$

式中，$pos$代表 token 在句子中的位置，$i$代表特征维度（对）的索引。

###### 缩放点积注意力（Scaled Dot-Product Attention）

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

- Q (Query)：查询矩阵，表示"我想要什么信息"，维度为`[batch_size, seq_len_q, d_model]`，`seq_len_q`表示查询序列的长度，`d_model`表示每个位置的特征维度
- K (Key)：键矩阵，表示"我有什么信息"，维度为`[batch_size, seq_len_k, d_model]`
- V (Value)：值矩阵，表示"具体的信息内容"，维度为`[batch_size, seq_len_v, d_model]`，并且键/值序列的长度满足`seq_len_k = seq_len_v`
-  $d_k$：每个头内部的键向量维度，在单头注意力中`d_k = d_model`，在多头注意力中`d_k = d_model / num_heads`

###### 多头注意力机制

多头注意力机制，是将原始的输入序列进行多组的自注意力处理，然后再将每一组得到的自注意力结果拼接起来，再通过一个线性层进行处理，得到最终的输出。
$$
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O \\
where\ head_i = Attention(QW_i^Q,\ KW_i^K,\ VW_i^V)
$$

1. 线性投影：每个头有自己独特的权重矩阵$W^Q_i,\ W^K_i,\ W^V_i$，以及对应的输入$Q_i,\ K_i,\ V_i$：

```
对于每个头 i (i = 1,2,...,h):
  Q_i = Q × W^Q_i    # [batch, seq, d_model] × [d_model, d_k] = [batch, seq, d_k]
  K_i = K × W^K_i    # [batch, seq, d_model] × [d_model, d_k] = [batch, seq, d_k]  
  V_i = V × W^V_i    # [batch, seq, d_model] × [d_model, d_v] = [batch, seq, d_v]
```

2. 各头独立计算注意力，每个头的输出维度为 `[batch, seq, d_v]`

$$
head_i = Attention(Q_i, K_i, V_i) = softmax(\frac{Q_i K_i^T}{\sqrt{d_k}}) V_i
$$

3. 拼接所有头的结果，拼接后维度为`[batch, seq, h × d_v]`

$$
Concat(head_1, ..., head_h) = [head_1 | head_2 | ... | head_h]
$$

4. 最终线性变换，$W^O$为输出投影矩阵（`[h x d_v, d_model]`），最终输出维度： `[batch, seq, d_model]`

$$
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W^O
$$



###### 位置前馈网络（Position-wise Feed-Forward Networks）

```python
# 前馈神经网络
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        # d_ff 默认设置为 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        """
        input: (batch_size, seq_len, d_model)
        output: (batch_size, seq_len, d_model)
        """
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x
```

###### Layer Normalization（层归一化）

层归一化用于解决“内部协变量偏移”，实现示例如下：

```python
class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a = nn.Parameter(torch.ones(d_model))
        self.b = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        # LayerNorm是对d_model而言的
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a * (x - mean) / (std + self.eps) + self.b
```

- 输入x形状是`[批量大小, 序列长度, 特征维度]`
- `self.a`和`self.b`：是可学习的缩放（scale）和偏移（shift）参数（一维张量），用于在归一化后恢复表达能力（避免归一化过度消除信息）。形状是 `(features,)`，其中`features`是输入张量的最后一个维度的大小，即特征维度。

##### Encoder

Encoder 由 N 个 Encoder Layer 组成，每一个 Encoder Layer 包括一个多头自注意力层和一个前馈神经网络：

<img src="./images/image-20250922091751191.png" alt="image-20250922091751191" style="zoom:67%;" />

处理流程：

- 多头自注意力子层：`output1 = MultiHead(x, x, x)`
- 残差连接 + LayerNorm：` x = LayerNorm(x + Dropout(output1))`
- 前馈神经网络子层：`output2 = FeedForward(x)`
- 残差连接 + LayerNorm：`x = LayerNorm(x + Dropout(output2))`

##### Decoder

Decoder Layer由一个多头掩码自注意力层、一个多头注意力层（编码器-解码器注意力）和一个前馈神经网络层组成。第2个注意力层是一个多头注意力层，该层使用第一个注意力层的输出作为 query，使用 Encoder 的输出作为 key 和 value，来计算注意力分数。

<img src="./images/image-20250919095805269.png" alt="image-20250919095805269" style="zoom:50%;" />

处理流程为：

- 掩码自注意力层：`output1 = MultiHead(x, x, x, mask)`（mask为因果掩码，用于防止看到未来的token）
- 残差连接 + LayerNorm：`x = LayerNorm(x + Dropout(output1))`
- 编码器-解码器注意力层：`output2 = MultiHead(x, enc_out, enc_out)`（需要padding掩码）
- 残差连接 + LayerNorm：`x = LayerNorm(x + Dropout(output2))`
- 前馈神经网络层：`output3 = FeedForward(x)`
- 残差连接 + LayerNorm：`x = LayerNorm(x + Dropout(output3))`

###### 解码器的掩码机制

解码器采用因果掩码（主对角线以上的元素为$-\infty$），应用在目标序列的注意力分数上，注意力计算的完整步骤为：

```
1. 计算注意力分数: scores = QK^T/√d_k
2. 应用mask: masked_scores = scores.masked_fill(mask == 0, -∞)  ← 在这里应用
3. 计算注意力权重: attention_weights = softmax(masked_scores)
4. 计算输出: output = attention_weights × V
```

----



- 三种核心模型架构：Encoder-Only（比如BERT）、Encoder-Decoder（比如T5，Text-To-Text Transfer Transformer）、Decoder-Only（比如GPT）

##### BERT

Bidirectional Encoder Representations from Transformers: 采用双向 Transformer 编码器架构

- 掩码语言建模 Masked Language Model (MLM)：训练模型来理解单词的上下文以及它们与句子中其他单词的关系。输入文本的一部分被 “屏蔽” 或随机替换为特殊标记（通常为[MASK]），模型需要根据上下文来预测原始标记。
- NSP（即下一个句子预测），核心思路是要求模型判断一个句对的两个句子是否是连续的上下文。
- **预训练-微调**的两阶段思想：在海量无监督语料上进行预训练来获得通用的文本理解与生成能力，然后在对应的下游任务上（使用少量有监督数据）进行微调。





- 推理模型（比如deepseek r1）的原理是怎样的？
