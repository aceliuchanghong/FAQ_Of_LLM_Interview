# 06 强化学习与大模型对齐

以前这个目录里只有一行外链，现在把从传统 RL 地基到大模型主流对齐算法（RLHF / PPO → DPO → GRPO）的主干内容补齐了，顺着看下来就能把那些总绕嘴的缩写和公式捋顺。

## 学习顺序

1. **[强化学习核心概念](强化学习核心概念.md)**
   MDP 马尔可夫决策过程、策略与价值函数、Bellman 方程、优势函数、探索与利用权衡，以及 Q-Learning → DQN、REINFORCE → Actor-Critic 两条经典路线。
2. **[大模型对齐-RLHF与PPO](大模型对齐-RLHF与PPO.md)**
   为什么 SFT 做完还不够、怎么把大模型看成 RL 智能体、Reward Model 偏好对训练、PPO 里的 4 个模型分工、Clip 截断和 KL 散度惩罚到底在防什么。
3. **[新一代对齐算法-DPO与GRPO](新一代对齐算法-DPO与GRPO.md)**
   DPO 怎么把独立的奖励模型和 RL 循环干掉、GRPO 怎么通过同题组采样干掉 Critic 并配合可验证奖励训出推理能力，附核心 PyTorch 代码和 SFT/PPO/DPO/GRPO 全维度对照表。

## 延伸阅读

- 系列完整教程链接（原笔记保留）：[强化学习系列合集](https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzU2NDAxMDMxOQ==&action=getalbum&album_id=3994192799708102658)
