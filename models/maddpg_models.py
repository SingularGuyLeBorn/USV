# FILE: models/maddpg_models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """
    MADDPG Actor: 局部观测 -> 动作概率 logits
    """

    def __init__(self, obs_dim, action_dim, hidden_dims):
        super(Actor, self).__init__()
        layers = []
        input_dim = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)  # Logits


class Critic(nn.Module):
    """
    MADDPG Critic: (全局状态 + 所有动作) -> Q值
    由于是多智能体，输入维度是 sum(obs_dims) + sum(action_dims)
    """

    def __init__(self, full_obs_dim, full_action_dim, hidden_dims):
        super(Critic, self).__init__()
        layers = []
        input_dim = full_obs_dim + full_action_dim
        for h in hidden_dims:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, full_obs, full_actions):
        # full_obs: (batch, num_agents * obs_dim)
        # full_actions: (batch, num_agents * action_dim) - OneHot encoded
        x = torch.cat([full_obs, full_actions], dim=1)
        return self.net(x)
# END OF FILE: models/maddpg_models.py