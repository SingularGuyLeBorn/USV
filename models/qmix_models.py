# FILE: models/qmix_models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class QMIXAgentNet(nn.Module):
    """
    单个智能体的 Q 网络 (局部 Q 值)
    这里使用 MLP 结构，而非 RNN，以保持与其他 Baseline 的公平对比。
    """

    def __init__(self, obs_dim, action_dim, hidden_dim):
        super(QMIXAgentNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, obs):
        return self.net(obs)


class QMIXMixer(nn.Module):
    """
    QMIX 的混合网络 (Mixing Network)
    输入: 所有 Agent 的 Q 值 (batch, num_agents) 和 全局状态 (batch, state_dim)
    输出: Q_total (batch, 1)
    """

    def __init__(self, num_agents, state_dim, mixing_embed_dim):
        super(QMIXMixer, self).__init__()

        self.num_agents = num_agents
        self.state_dim = state_dim
        self.embed_dim = mixing_embed_dim

        # Hypernetwork 1: 生成第一层的权重 (state -> weights)
        # 输出维度是 num_agents * embed_dim，之后会 reshape
        self.hyper_w_1 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.num_agents * self.embed_dim)
        )

        # Hypernetwork 1 bias
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # Hypernetwork 2: 生成第二层的权重
        self.hyper_w_2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )

        # Hypernetwork 2 bias (输出标量)
        self.hyper_b_2 = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1)
        )

    def forward(self, agent_qs, states):
        # agent_qs: (batch_size, num_agents)
        # states: (batch_size, state_dim)
        bs = agent_qs.size(0)

        # 1. 生成第一层权重 W1 和偏差 b1
        # 强制权重为正 (使用 abs)
        w1 = torch.abs(self.hyper_w_1(states))
        w1 = w1.view(bs, self.num_agents, self.embed_dim)  # (bs, n_agents, embed)

        b1 = self.hyper_b_1(states)
        b1 = b1.view(bs, 1, self.embed_dim)

        # 2. 计算隐藏层
        # inputs: (bs, 1, n_agents)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)  # (bs, 1, embed)

        # 3. 生成第二层权重 W2 和偏差 b2
        w2 = torch.abs(self.hyper_w_2(states))
        w2 = w2.view(bs, self.embed_dim, 1)  # (bs, embed, 1)

        b2 = self.hyper_b_2(states)
        b2 = b2.view(bs, 1, 1)

        # 4. 计算最终输出 Q_tot
        q_tot = torch.bmm(hidden, w2) + b2  # (bs, 1, 1)

        return q_tot.view(bs, 1)
# END OF FILE: models/qmix_models.py