# FILE: docs/SYSTEM_ARCHITECTURE_AND_CONFIG.md

# 无人艇集群(USV)协同任务分配 - 系统架构与实验设置文档

> **版本**: Stable 1.0 (Based on QMIX + PBRS)
> **日期**: 2025-12-06
> **描述**: 本文档详细说明了当前实验环境的物理模型、奖励机制（Reward Engineering）、训练流程（Workflow）以及关键超参数设置。

---

## 1. 仿真环境定义 (Environment Definition)

### 1.1 物理场景
*   **地图尺寸**: $1000m \times 1000m$ 二维连续平面。
*   **智能体 (Agents)**: 6 艘 USV。
    *   **属性**: 具有不同的速度 ($20 \sim 30 m/s$) 和 战斗力 ($10 \sim 15$)。
    *   **出生点**: 地图左下角 $20\%$ 区域内随机生成。
*   **目标 (Targets)**: 6 个敌方目标。
    *   **属性**: 具有抵抗值 ($25 \sim 35$)，位置在地图右半部分随机生成。
    *   **状态**: 存活 (`alive=1.0`) 或 死亡 (`alive=0.0`)。
*   **高耗能区**: 区域 `[300, 700, 0, 1000]`，在此区域内移动消耗倍增。

### 1.2 观测空间 (Observation Space)
每个智能体 $i$ 接收局部观测 $o_i$（已归一化到 $[0, 1]$ 或 $[-1, 1]$）：
1.  **自身特征**: 归一化位置 $(x, y)$，归一化速度，归一化战斗力，**上一时刻的动作意图** (Last Action)，是否在高耗能区。
2.  **ID特征**: One-hot 编码。
3.  **队友特征**: 其他所有队友的相对位置 $(\Delta x, \Delta y)$ 和 动作意图。
4.  **目标特征**: 所有目标的相对位置、距离、抵抗值、是否在射程内、存活标志位。

### 1.3 动作空间 (Action Space)
离散动作空间 $A = \{0, 1, \dots, N\}$，其中 $N=6$。
*   **Action 0**: 待机 (Standby)。
*   **Action $k$ ($1 \le k \le 6$)**: 锁定并攻击第 $k$ 个目标。
*   **移动逻辑**: 选择目标 $k$ 后，USV 会自动向目标 $k$ 的当前位置移动。
*   **动作屏蔽 (Masking)**: 如果目标 $k$ 已死亡，则对应的动作被屏蔽 (Masked)，不可选。

---

## 2. 奖励工程 (Reward Engineering)

为了解决“稀疏奖励”导致的收敛困难，本项目采用了 **基于势能的奖励塑形 (Potential-Based Reward Shaping, PBRS)** 理论，结合任务终结奖励。

**核心原则**: $R_{total} = R_{dense} + R_{sparse} + R_{penalty}$

### 2.1 稠密引导奖励 (Dense Shaping Rewards)
这部分奖励旨在引导智能体“学会走路”，且在数学上保证不改变最优策略。

| 名称 | 公式/逻辑 | 说明 | 系数 (`yaml`) |
| :--- | :--- | :--- | :--- |
| **PBRS (势能)** | $F = \gamma \Phi(s') - \Phi(s)$ | $\Phi(s)$ 定义为Agent到最近存活目标的负距离。引导Agent靠近敌人。 | `pbrs_scale: 5.0` |
| **Lock-on** | $d(agent, target) \le Range$ | 只要进入射程并保持锁定，每步给予微小奖励。 | `lock_on_bonus: 0.05` |
| **Damage** | $Power \times Scale$ | 造成伤害即给分。 | `damage_scale: 0.5` |
| **Team Focus** | $(N_{attackers} - 1) \times Bonus$ | **集火奖励**。如果多人攻击同一目标，给予额外奖励，鼓励协作。 | `team_focus_bonus: 0.2` |

### 2.2 稀疏终结奖励 (Sparse Goal Rewards)
决定胜负的关键奖励，数值必须显著大于每步的累积奖励。

| 名称 | 逻辑 | 数值 (`yaml`) |
| :--- | :--- | :--- |
| **Kill Bonus** | 击杀任意一个目标 | `+50.0` |
| **All-Kill Bonus** | 击杀所有目标 (胜利) | `+200.0` |

### 2.3 惩罚项 (Penalties)
| 名称 | 逻辑 | 数值 (`yaml`) |
| :--- | :--- | :--- |
| **Time Penalty** | 每经过一步 (Step) | `-0.02` (迫使快速解决) |
| **Standby Penalty** | 动作选择 0 (挂机) | `-0.2` (严厉禁止消极避战) |
| **Move Cost** | $Speed \times Cost$ | `-0.05` (模拟燃油/能量消耗) |

---

## 3. 训练与评估流程 (Standard RL Workflow)

为了解决 "Training-Inference Gap"，我们实施了严格的训练/评估分离流程。

### 3.1 阶段一：热身 (Warmup)
*   **步数**: $0 \sim 5,000$ 步。
*   **策略**: **完全随机** (Random Uniform)。
*   **目的**: 填充 Replay Buffer，避免训练初期因样本不足导致的过拟合。

### 3.2 阶段二：训练 (Training Loop)
*   **步数**: $5,000 \sim 3,000,000$ 步。
*   **探索策略**: **Epsilon-Greedy**。
    *   `epsilon` 从 `1.0` 线性衰减至 `0.05` (在 Step 50,000 时完成衰减)。
    *   **目的**: 早期充分探索，中期快速收敛到利用阶段。
*   **参数更新**:
    *   **Off-Policy**: 从 Buffer 中采样 Batch ($128$)。
    *   **Soft Update**: Target Network 使用 $\tau=0.005$ 进行平滑更新，而非硬截断。
*   **日志指标**: `TrainEps` (当前噪声), `Succ` (包含噪声的成功率，仅供参考)。

### 3.3 阶段三：评估 (Evaluation Loop)
*   **频率**: 每 `20,000` 步触发一次。
*   **策略**: **Greedy (贪婪策略)**。
    *   强制 `epsilon = 0.0`。
    *   这是检验模型真实能力的唯一标准。
*   **一致性保证**:
    *   使用 **固定种子列表** (`10042` ~ `10073` 等100个种子)。
    *   确保每次评估面对的地图地形、怪刷新点完全一致，从而公平比较不同 Step 的模型性能。

---

## 4. 关键超参数 (Hyperparameters)

### 4.1 算法参数 (QMIX)
| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| `gamma` | 0.99 | 折扣因子 |
| `lr` | 0.0005 | Adam 学习率 |
| `batch_size` | 128 | 批量大小 |
| `buffer_size` | 100,000 | 经验回放池容量 (防止遗忘) |
| `hidden_dim` | 128 | Agent RNN/MLP 隐藏层 |
| `mixing_embed` | 64 | Hypernetwork 嵌入维度 |
| `clip_grad` | 10.0 | 梯度裁剪阈值 |

### 4.2 环境限制
| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| `max_steps` | 300 | 单局最大步数，超时判负 |
| `num_agents` | 6 | 我方数量 |
| `num_targets` | 6 | 敌方数量 |

---

## 5. 如何解读日志

1.  **`TrainEps`**: 必须看到它在前 50k 步内迅速下降。
2.  **`W_Norm` (Weight Norm)**: 模型权重的范数。只要它在变化（例如 `15.12` -> `15.15`），说明模型正在学习（梯度在更新）。如果长时间不变，说明模型“死”了（梯度消失）。
3.  **Gap**: 训练时的 `Succ` 可能只有 40% (因为有噪声乱跑)，但评估时的 `WinRate` 可能已经达到 80%。**以 Evaluation 报表为准。**
4.  **Kill Distribution**: 评估报表中的直方图。理想情况是 `ALL(6)` 的比例逐渐从 0% 上升到 90% 以上。

```markdown
# 典型评估日志示例
[Kill Distribution Analysis] (N=100)
   ZERO   : █░░░░░░░░░░░░░░░░░░░░░░░░ 005 (  5.0%)
   ...
🏆 ALL(6) : ████████████████████░░░░░ 082 ( 82.0%)  <-- 关注这个指标
```