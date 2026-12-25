# 新一代对齐算法：DPO 与 GRPO

看完了 [上一篇 PPO](大模型对齐-RLHF与PPO.md)，大家最头疼的就两件事：**一是 4 个模型太吃显存，二是 RL 训练太不稳定**。这两年业界最火的两个解法正好顺着这两条痛点往下砍：
- **DPO**：干脆把独立 RM 和在线 RL 循环**全砍了**，直接用离线偏好对做优化；
- **GRPO**（DeepSeek 路线）：保留在线采样探索的优势，但**把 Critic 砍了**，用同题组内相对得分当基线。

![PPO vs DPO vs GRPO 对比](../using_files/img/diagrams/06_ppo_dpo_grpo_compare.png)

---

## 1. DPO（Direct Preference Optimization，直接偏好优化）

### 核心想法：绕开奖励模型，直接比对数概率

DPO 论文里最漂亮的一步数学推导是：在带 KL 约束的 RLHF 目标下，理论上**最优策略 $\pi^*$ 和奖励函数 $r(x, y)$ 之间有一一对应的解析关系**：

$$r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \text{常数}$$

把它直接塞回上一篇的 RM Pairwise Loss $\big(-\log\sigma(r(x, y_w) - r(x, y_l))\big)$ 里，那个麻烦的常数刚好正负抵消掉，独立 RM 也就彻底不需要了！最终得到的 **DPO 损失函数**就长这样：

$$
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w | x)}{\pi_{\text{ref}}(y_w | x)} - \beta \log \frac{\pi_\theta(y_l | x)}{\pi_{\text{ref}}(y_l | x)} \right) \right]
$$

| 符号 | 含义 |
| :--- | :--- |
| $\pi_\theta$ | 正在训练的策略模型（通常从 SFT 权重启动） |
| $\pi_{\text{ref}}$ | 冻结的参考模型（通常也是 SFT 权重，可提前把 logprob 算好缓存下来省显存） |
| $(x, y_w, y_l)$ | 偏好三元组：`x` 是问题，`y_w` 是更好的回答，`y_l` 是更差的回答 |
| $\sigma(\cdot)$ | Sigmoid 函数 |
| $\beta$ | KL 约束强度（常见 `0.05 ~ 0.5`，如 `0.1`） |

翻译成人话就是：**对于每一对好/差回答，我要让当前模型对 `y_w` 相对参考模型的提升幅度，明显高于对 `y_l` 的变化幅度**。整个过程像一个极简单的二分类交叉熵，完全不用在线采样生成，也不用管 Critic 和 GAE，拿 TRL 的 `DPOTrainer` 一晚上就能稳稳跑完。

### 极简 PyTorch Loss 写法

```python
import torch.nn.functional as F

def dpo_loss(pi_logp_w, pi_logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    # 分别计算好回答和差回答相对于参考模型的 log 概率差
    logits_w = pi_logp_w - ref_logp_w
    logits_l = pi_logp_l - ref_logp_l
    # 拉大好回答和差回答的隐式奖励差距
    return -F.logsigmoid(beta * (logits_w - logits_l)).mean()
```

### DPO 的局限

好用归好用，DPO 毕竟是 **Off-policy（纯离线）** 的：它只能盯着事先标好的那批 $(x, y_w, y_l)$ 学，没法像在线 RL 那样自己多试几条新路径去拿反馈。实际跑起来还经常碰到一种怪现象：**`y_w` 和 `y_l` 两个概率同时往下掉**，只是 `y_l` 掉得更快一点（有时候可以混一点 SFT loss 稳住）。

---

## 2. GRPO（Group Relative Policy Optimization）

做数学题、写代码、按严格格式调工具时，我们压根不需要人去标偏好对，因为**答案对不对、代码跑不跑得过单测、JSON 格式合不合法，用几行 Python 代码就能 100% 自动判分（Verifiable Reward，可验证奖励）**！

**GRPO**（DeepSeekMath / DeepSeek-R1 爆火的核心算法）的做法特别聪明：
既然 PPO 最占显存的是那个跟 Actor 一样大的 **Critic 价值模型**，那干脆**不要 Critic 了**！怎么估当前题目的“平均水平基线”呢？

**同一道题，直接让模型自己生成一组 $G$ 个回答** $\{o_1, o_2, \dots, o_G\}$（比如 `G=4` 或 `8`），每个回答分别拿奖励分 $r_i$，然后直接用**这组内部的均值和标准差**做归一化，算出每个回答的相对优势：

$$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon_{\text{num}}}$$

- 比这组平均水平答得好的，$A_i > 0$，拉高生成概率；
- 比平均水平差的，$A_i < 0$，压低生成概率；
- 整个目标函数依然保留 PPO 的 **Clip 截断** 和相对参考模型的 **KL 惩罚**：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \left[ \min\big(r_{i,t}(\theta) A_i, \; \text{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon) A_i\big) - \beta \, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) \right]$$

### 三个关键超参调大调小有什么影响？

- **$G$（组采样大小，如 `4 / 8 / 16`）**：
  - 调大：基线均值和标准差估计更稳，方差小，不容易出现“这一组全答错/全答对导致 $A_i$ 全为 0 白算一步”；但生成采样耗时和显存也线性往上涨。
  - 调小：算得快，但估计噪音大。
- **$\epsilon$（PPO/GRPO 截断范围，常用 `0.2`）**：
  - 调大：单步允许策略改得更激进，收敛可能快一点，但也容易晃崩；
  - 调小：每步都很稳很保守，但可能半天学不动。
- **$\beta$（KL 惩罚系数，常用 `0.001 ~ 0.04`，比如 `0.01`）**：
  - 调大：把策略死死拴在初始 SFT 模型附近，不容易变疯或忘词，但探索上限也被压住了；
  - 调小：放得更开，推理探索更自由，但要盯防胡言乱语、语言混杂或长度失控。

### 核心流程参考代码（便于看懂思路）

```python
import torch

def reward_function(output, expected_tag):
    """极简可验证奖励示例：同时奖励正确标签和正确格式"""
    if expected_tag in output:
        return 1.0
    elif "<tool>" in output:
        return 0.1  # 格式对了先给点甜头，引导模型先学会套格式
    return 0.0

G = 4          # 同一问题采样 4 个回答
epsilon = 0.2  # 截断参数
beta = 0.01    # KL 惩罚系数

# 1. 组采样（开启温度采样保证多样性，否则 4 条全一样方差为 0）
outputs = [policy_model.generate(prompt, do_sample=True, temperature=0.8) for _ in range(G)]

# 2. 打分并计算组内相对优势（替代 Critic！）
rewards = torch.tensor([reward_function(y, "<tool>code</tool>") for y in outputs], dtype=torch.float32)
advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

# 3. 拿到新策略/旧策略/参考模型的 token 级 log_prob 后算 PPO Clip + KL 损失
ratio = torch.exp(new_logp - old_logp.detach())
surr1 = ratio * advantages.unsqueeze(-1)
surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * advantages.unsqueeze(-1)

# 常用无偏 KL 近似估计：exp(ref - new) - (ref - new) - 1
kl = torch.exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1.0
loss = -(torch.min(surr1, surr2) - beta * kl).mean()
```

（实战里跑大规模 GRPO，通常不会拿原生 `generate()` 这么慢地采，而是配合 **VERL** 或 TRL + vLLM 异步采样引擎一起跑。）

---

## 3. 顺便一提：GSPO 是啥？

看最近论文可能还会碰到 **GSPO（Group Sequence Policy Optimization，Qwen 团队路线）**。它针对 GRPO 在长文本/MoE 上 token 级重要度采样容易晃的问题，把概率比值 $r(\theta)$ 和截断从 **token 级改成了整条序列（Sequence）级**（对整句长度做几何平均归一化），长思维链和 MoE 模型 RL 训练稳了不少。

---

## 4. 全维度速查：SFT vs PPO vs DPO vs GRPO

| 对比项 | SFT | PPO | DPO | GRPO |
| :--- | :--- | :--- | :--- | :--- |
| 需要驻留几个同量级模型 | 1 | **4**（Actor/Critic/Ref/RM） | 2（Policy/Ref，Ref 可预缓存） | 2（Policy/Ref）+ 规则/RM |
| 训练类型 | 有监督离线 | 在线 On-policy | 离线 Off-policy | 在线 On-policy |
| 数据形态 | `(x, y)` 示范答案 | `x` + 奖励模型打分 | `(x, y_w, y_l)` 偏好对 | `x` + 可验证规则/奖励函数 |
| 显存与工程复杂度 | 最低 | 最高、难调 | 较低、像 SFT 一样稳 | 中等（采样耗时是大头） |
| 典型场景 | 教格式、领域指令打底 | 通用人类偏好精细对齐 | 小团队做偏好对齐/去幻觉 | 数学、代码、逻辑推理、工具路由 |

### Reference(参考文档)

* [Direct Preference Optimization (DPO 原论文)](https://arxiv.org/abs/2305.18290)
* [DeepSeekMath / GRPO 原论文](https://arxiv.org/abs/2402.03300)
* [HuggingFace TRL 文档（DPOTrainer / GRPOTrainer）](https://huggingface.co/docs/trl/index)
* [VERL 强化学习训练框架](https://github.com/volcengine/verl)
