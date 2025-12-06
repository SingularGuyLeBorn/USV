# FILE: models/qmix_models.py
# [Restored Baseline Model]
# 包含:
# 1. 强制类型转换 (int)。
# 2. Hypernetwork 极小初始化 (std=0.001)。
# 3. AgentNet 使用 LayerNorm 防止梯度消失/爆炸。
# 4. Mixer 输入 State 使用 Tanh 约束。

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super(ResidualBlock, self).__init__()
        dim = int(hidden_dim)
        self.layer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )

    def forward(self, x):
        return F.relu(x + self.layer(x))


class QMIXAgentNet(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super(QMIXAgentNet, self).__init__()

        obs_dim = int(obs_dim)
        action_dim = int(action_dim)
        hidden_dim = int(hidden_dim)

        # 此时还没有全网络 Tanh，保留 ReLU + LayerNorm 结构
        self.fc1 = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # 保留 ResBlock，这是好东西
        self.res_block = ResidualBlock(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, action_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, obs):
        x = self.fc1(obs)
        x = self.res_block(x)
        q = self.fc2(x)
        return q


class QMIXMixer(nn.Module):
    def __init__(self, num_agents, state_dim, mixing_embed_dim):
        super(QMIXMixer, self).__init__()

        self.num_agents = int(num_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(mixing_embed_dim)

        # Hypernetwork 1
        self.hyper_w_1 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.num_agents * self.embed_dim)
        )
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # Hypernetwork 2
        self.hyper_w_2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        self.hyper_b_2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1)
        )

        # [KEY] 极小初始化
        self.init_hyper_weights()

    def init_hyper_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # 强制最后一层极小
        self.hyper_w_1[2].weight.data.normal_(std=0.001)
        self.hyper_w_1[2].bias.data.fill_(0)
        self.hyper_w_2[2].weight.data.normal_(std=0.001)
        self.hyper_w_2[2].bias.data.fill_(0)

        self.hyper_b_1.weight.data.normal_(std=0.001)
        self.hyper_b_2[2].weight.data.normal_(std=0.001)

    def forward(self, agent_qs, states):
        bs = agent_qs.size(0)

        # Tanh 约束 State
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
# END OF FILE: models/qmix_models.py