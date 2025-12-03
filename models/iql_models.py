# -*- coding: utf-8 -*-
"""
IQL 算法所需的神经网络模型。
"""
import torch
import torch.nn as nn
from typing import List


class Q_Network(nn.Module):
    """
    一个简单的全连接神经网络 (MLP)，用于逼近 Q 函数。
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int]):
        """
        初始化 Q 网络。

        Args:
            obs_dim (int): 观测空间的维度。
            action_dim (int): 动作空间的维度。
            hidden_dims (List[int]): 隐藏层神经元数量的列表。
        """
        super(Q_Network, self).__init__()

        layers = []
        input_dim = obs_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU())
            input_dim = h_dim

        layers.append(nn.Linear(input_dim, action_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        Args:
            obs (torch.Tensor): 观测输入，形状为 (*, obs_dim)。

        Returns:
            torch.Tensor: 每个动作对应的 Q 值，形状为 (*, action_dim)。
        """
        return self.net(obs)