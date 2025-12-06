# FILE: models/stable_qmix_models.py
# [Module A: Stable Architecture]
# 实现了基于 Tanh 和 ResNet 的高稳定性 QMIX 网络结构。
# 用于对比实验: Baseline vs Baseline+A

import torch
import torch.nn as nn
import torch.nn.functional as F


class TanhResBlock(nn.Module):
    """
    [Module A Component]
    双重约束残差块:
    1. LayerNorm: 标准化分布
    2. Tanh: 限制数值范围 [-1, 1]
    3. Residual: 保证梯度传导
    """

    def __init__(self, hidden_dim):
        super(TanhResBlock, self).__init__()
        dim = int(hidden_dim)
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Tanh(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.Tanh(),
            nn.Linear(dim, dim)
        )

    def forward(self, x):
        return x + self.block(x)


class StableAgentNet(nn.Module):
    """
    [Module A Agent]
    使用 ResNet 替代原来的 MLP
    """

    def __init__(self, obs_dim, action_dim, hidden_dim):
        super(StableAgentNet, self).__init__()

        obs_dim = int(obs_dim)
        action_dim = int(action_dim)
        hidden_dim = int(hidden_dim)

        # 输入映射
        self.fc_in = nn.Linear(obs_dim, hidden_dim)

        # 深层特征提取 (2层 ResBlock)
        self.res_1 = TanhResBlock(hidden_dim)
        self.res_2 = TanhResBlock(hidden_dim)

        # 输出层 (Linear, Q值本身需要无界)
        self.fc_out = nn.Linear(hidden_dim, action_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Tanh 激活函数推荐 Xavier 初始化
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, obs):
        x = self.fc_in(obs)
        x = self.res_1(x)
        x = self.res_2(x)
        q = self.fc_out(x)
        return q


class StableMixer(nn.Module):
    """
    [Module A Mixer]
    对 State 和 Hypernet 中间层进行 Tanh 约束
    """

    def __init__(self, num_agents, state_dim, mixing_embed_dim):
        super(StableMixer, self).__init__()

        self.num_agents = int(num_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(mixing_embed_dim)

        # Hypernetwork 1
        self.hyper_w_1 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.Tanh(),  # 约束
            nn.Linear(self.embed_dim, self.num_agents * self.embed_dim)
        )
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # Hypernetwork 2
        self.hyper_w_2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.Tanh(),  # 约束
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        self.hyper_b_2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.Tanh(),
            nn.Linear(self.embed_dim, 1)
        )

        # 初始化
        self.apply(self._init_weights)
        self.init_hyper_weights()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def init_hyper_weights(self):
        """极小初始化，防止开局梯度爆炸"""
        self.hyper_w_1[2].weight.data.normal_(std=0.001)
        self.hyper_w_1[2].bias.data.fill_(0)
        self.hyper_w_2[2].weight.data.normal_(std=0.001)
        self.hyper_w_2[2].bias.data.fill_(0)
        self.hyper_b_2[2].weight.data.normal_(std=0.001)
        self.hyper_b_2[2].bias.data.fill_(0)

    def forward(self, agent_qs, states):
        bs = agent_qs.size(0)

        # 1. 状态约束 (关键!)
        states = torch.tanh(states)

        w1 = torch.abs(self.hyper_w_1(states))
        b1 = self.hyper_b_1(states)
        w1 = w1.view(bs, self.num_agents, self.embed_dim)
        b1 = b1.view(bs, 1, self.embed_dim)

        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)

        w2 = torch.abs(self.hyper_w_2(states))
        b2 = self.hyper_b_2(states)
        w2 = w2.view(bs, self.embed_dim, 1)
        b2 = b2.view(bs, 1, 1)

        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(bs, 1)
# END OF FILE: models/stable_qmix_models.py