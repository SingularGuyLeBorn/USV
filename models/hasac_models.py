# FILE: models/hasac_models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionLayer(nn.Module):
    """
    多头自注意力层
    """

    def __init__(self, input_dim, hidden_dim, num_heads=4):
        super(SelfAttentionLayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.query = nn.Linear(input_dim, hidden_dim)
        self.key = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, input_dim)  # Residual connect back to input dim

    def forward(self, x):
        # x: (batch, num_agents, input_dim)
        B, N, D = x.shape

        q = self.query(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # (B, H, N, d_h)
        k = self.key(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        v = self.value(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)

        context = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, N, -1)

        # Output projection + Residual
        out = self.out_proj(context)
        return x + F.relu(out)


class UtilityActor(nn.Module):
    """
    HA-SAC 的核心创新: Utility Actor
    输出不是动作概率，而是对每个目标及其自身的效用值 (Utility Matrix Row)。
    """

    def __init__(self, obs_dim, num_targets, hidden_dim, num_heads=4):
        super(UtilityActor, self).__init__()
        # 输出维度: N个目标 + 1个待机
        self.action_dim = num_targets + 1

        # 特征提取
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        # 注意力层 (处理 Agent 间的潜在关系? 或者是处理 Obs 内部?
        # 这里简化为对 Embedding 后的特征做处理)
        # 实际上 HA-SAC 的 Attention 通常是 Inter-Agent，但作为独立模块，这里先用 MLP
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.out = nn.Linear(hidden_dim, self.action_dim)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        # 输出 Logits，代表 Utility
        return self.out(x)


class AttentionCritic(nn.Module):
    """
    Centralized Critic with Attention
    """

    def __init__(self, full_obs_dim, full_action_dim, hidden_dim, num_heads=4):
        super(AttentionCritic, self).__init__()
        input_dim = full_obs_dim + full_action_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # 注意：这里如果全连接了所有 input，Attention 很难直接加在 vector 上。
        # 理想情况是把 global state 拆回 agents 维度做 attention。
        # 为简化实现且保证运行，这里使用 standard MLP Critic for now，
        # 真正的 Attention Critic 需要复杂的 shape 变换。
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q_out = nn.Linear(hidden_dim, 1)

    def forward(self, full_obs, full_actions):
        x = torch.cat([full_obs, full_actions], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.q_out(x)
# END OF FILE: models/hasac_models.py