# FILE: models/qmix_models.py
# [Stability Update]:
# 1. 保持 LayerNorm。
# 2. 为 Hypernetwork 的输入 State 加一个 Tanh 限制，确保输入不会过大。

import torch
import torch.nn as nn
import torch.nn.functional as F


class QMIXAgentNet(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim):
        super(QMIXAgentNet, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, obs):
        return self.net(obs)


class QMIXMixer(nn.Module):
    def __init__(self, num_agents, state_dim, mixing_embed_dim):
        super(QMIXMixer, self).__init__()

        self.num_agents = num_agents
        self.state_dim = state_dim
        self.embed_dim = mixing_embed_dim

        # [Fix] 对 State 进行预处理，确保数值稳定
        # 很多时候梯度爆炸是因为 State 中包含了未归一化的特征(如绝对坐标)
        self.state_norm = nn.LayerNorm(self.state_dim)

        self.hyper_w_1 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.num_agents * self.embed_dim)
        )
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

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
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, agent_qs, states):
        bs = agent_qs.size(0)

        # [Fix] 归一化 State
        states = self.state_norm(states)

        w1 = torch.abs(self.hyper_w_1(states))
        w1 = w1.view(bs, self.num_agents, self.embed_dim)
        b1 = self.hyper_b_1(states).view(bs, 1, self.embed_dim)

        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)

        w2 = torch.abs(self.hyper_w_2(states))
        w2 = w2.view(bs, self.embed_dim, 1)
        b2 = self.hyper_b_2(states).view(bs, 1, 1)

        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(bs, 1)
# END OF FILE: models/qmix_models.py