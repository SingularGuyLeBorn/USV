# FILE: README.md

# 无人艇集群时敏任务分配系统
## Time-Sensitive USV Swarm Task Allocation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.0-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 项目概述

本项目实现了一个基于深度强化学习的无人艇（USV）集群任务分配系统，重点关注**时间敏感性**在多智能体协同决策中的影响。

### 核心特性

- 🚢 **真实海战场景模拟**：1000m×1000m 海域，6艘异构USV对抗3个移动目标
- ⚡ **时敏性建模**：显式建模算法计算延迟对任务成功率的影响
- 🧠 **三种算法对比**：
  - **MA-SAC**：多智能体软演员-评论家（基线）
  - **Att-MA-SAC**：注意力增强版（高精度但高延迟）
  - **HA-SAC**：混合启发式版（提出方法，最优综合性能）
- 📊 **完整实验跟踪**：SwanLab + 详细日志 + 耗时统计

---

## 🚀 快速开始

### 环境要求

- **操作系统**：Windows/Linux/MacOS
- **Python**：3.10+
- **GPU**：NVIDIA GPU（推荐，支持CUDA 12.4+）
- **内存**：建议 8GB+

### 安装步骤

#### 1. 创建虚拟环境（使用 UV）
```powershell
# 安装 uv（如果还未安装）
pip install uv

# 创建新的Python环境
uv venv .venv --python 3.10
```

#### 2. 激活虚拟环境
```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux/MacOS
source .venv/bin/activate
```

#### 3. 安装依赖
```powershell
# 使用 uv 安装所有依赖（包含GPU版本的PyTorch）
uv pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install numpy==1.26.4
uv pip install gymnasium==0.29.1
uv pip install scipy==1.11.4
uv pip install matplotlib==3.8.3
uv pip install seaborn==0.13.2
uv pip install swanlab==0.3.24
uv pip install tqdm==4.66.2
```

---

## 📂 项目结构
```
usv-swarm-allocation/
├── .gitignore                 # Git忽略配置
├── README.md                  # 项目说明（本文件）
├── pyproject.toml            # UV项目配置
├── src/
│   ├── __init__.py           # 包初始化
│   ├── config.py             # 全局配置参数
│   ├── train.py              # 训练主程序
│   ├── visualize.py          # 可视化工具
│   ├── environment/
│   │   ├── __init__.py
│   │   └── usv_env.py        # 自定义Gym环境
│   ├── models/
│   │   ├── __init__.py
│   │   └── networks.py       # 神经网络定义
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py     # Agent基类
│   │   ├── ma_sac.py         # MA-SAC算法
│   │   ├── att_ma_sac.py     # Att-MA-SAC算法
│   │   └── ha_sac.py         # HA-SAC算法（提出方法）
│   └── utils/
│       ├── __init__.py
│       ├── logger.py         # 日志管理
│       └── timer.py          # 耗时统计
├── logs/                     # 训练日志（自动生成）
├── checkpoints/              # 模型检查点（自动生成）
└── results/                  # 实验结果（自动生成）
```

---

## 🎮 使用方法

### 训练所有算法
```powershell
python src/train.py
```

### 训练特定算法
```powershell
# 只训练 MA-SAC
python src/train.py --algorithm ma_sac

# 只训练 Att-MA-SAC
python src/train.py --algorithm att_ma_sac

# 只训练 HA-SAC
python src/train.py --algorithm ha_sac
```

### 自定义训练参数
```powershell
python src/train.py --episodes 2000 --batch_size 128 --save_interval 100
```

---

## 📊 实验结果

训练完成后，结果将保存在 `results/` 目录：

- **学习曲线**：`results/comparison_plot.png`
- **SwanLab追踪**：访问命令行输出的URL查看详细指标
- **模型检查点**：`checkpoints/{algorithm}_best.pth`

### 预期性能对比

| 算法 | 收敛速度 | 最终奖励 | 计算延迟 | 冲突率 |
|------|---------|---------|---------|--------|
| MA-SAC | 慢 | 中等 | 低 | 高 |
| Att-MA-SAC | 中等 | 高 | **高** | 中 |
| **HA-SAC** | **快** | **最高** | **低** | **最低** |

---

## 🔬 算法原理

### 问题建模

- **状态空间**：$s_t = [p_{usv}, v_{usv}, c_{usv}, p_{target}, v_{target}, r_{target}]$
- **动作空间**：$a \in \{0, 1, ..., N\}$（0=待机，1~N=选择目标ID）
- **奖励函数**：

$$R_{total} = R_{mission} + R_{distance} - P_{conflict} - P_{latency}$$

### 时敏性建模

- **MA-SAC**：$P_{latency} = 0.1 \cdot M$（基准延迟）
- **Att-MA-SAC**：$P_{latency} = 2.0 \cdot (M+N)^2$（注意力机制的$O(n^2)$复杂度）
- **HA-SAC**：$P_{latency} = 0.2 \cdot (M+N)$（匈牙利算法的$O(n)$复杂度）

### HA-SAC 架构创新
```
输入状态 → 注意力编码器 → 效用矩阵 (M×N) → 匈牙利算法 → 无冲突动作
         [深度学习部分]                    [运筹学部分]
```

**优势**：
1. 利用深度学习捕捉复杂特征
2. 用传统算法保证全局最优
3. 计算复杂度低，适合实时场景

---

## 📈 监控与调试

### SwanLab 实时监控

训练时会自动启动 SwanLab 追踪，监控以下指标：

- Episode Reward
- Success Rate
- Conflict Rate
- Computation Latency
- Loss (Actor/Critic)

### 日志文件

所有训练日志保存在 `logs/train_{timestamp}.log`：
```
2025-01-15 10:30:45 | INFO | [MA-SAC] Episode 100/1000 | Reward: 245.3 | Time: 0.15s
2025-01-15 10:30:50 | INFO | [Att-MA-SAC] Episode 100/1000 | Reward: 312.7 | Time: 2.34s
2025-01-15 10:30:52 | INFO | [HA-SAC] Episode 100/1000 | Reward: 398.1 | Time: 0.22s
```

---

## 🛠️ 配置说明

所有超参数在 `src/config.py` 中统一管理：
```python
# 环境参数
MAP_SIZE = 1000              # 地图尺寸（米）
NUM_USVS = 6                 # USV数量
NUM_TARGETS = 3              # 目标数量

# 训练参数
EPISODES = 1000              # 训练轮数
BATCH_SIZE = 64              # 批次大小
LEARNING_RATE = 3e-4         # 学习率
GAMMA = 0.99                 # 折扣因子
```

---

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

---

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

---

## 📧 联系方式

如有问题，请通过以下方式联系：

- **Issue Tracker**：[GitHub Issues](https://github.com/yourusername/usv-swarm-allocation/issues)
- **Email**：your.email@example.com

---

## 🙏 致谢

- OpenAI Gym/Gymnasium 社区
- PyTorch 团队
- SwanLab 开发者

---

**⭐ 如果这个项目对您有帮助，请给个 Star！**

# END OF FILE: README.md