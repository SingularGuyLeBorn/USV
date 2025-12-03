# -*- coding: utf-8 -*-
"""
一个通用的、适用于多智能体设置的经验回放池。
"""
import numpy as np
import torch
from typing import Tuple, Dict, Any


class ReplayBuffer:
    """
    一个标准的多智能体经验回放池。

    该实现假设所有智能体的观测和动作维度是相同的。
    它将每个智能体的经验独立存储，但在采样时会为所有智能体返回在同一步骤的经验。
    """

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, num_agents: int, device: torch.device):
        """
        初始化经验回放池。

        Args:
            capacity (int): 经验池的最大容量。
            obs_dim (int): 单个智能体的观测维度。
            action_dim (int): 单个智能体的动作维度。
            num_agents (int): 智能体的数量。
            device (torch.device): 计算设备 (CPU or CUDA)。
        """
        self.capacity = int(capacity)
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        self._ptr = 0
        self._size = 0

        # 初始化存储容器
        self.obs = np.zeros((self.capacity, self.num_agents, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.num_agents), dtype=np.int64)
        self.rewards = np.zeros((self.capacity, self.num_agents), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.num_agents, self.obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, self.num_agents), dtype=np.bool_)

    def __len__(self) -> int:
        """返回当前存储的经验数量。"""
        return self._size

    def push(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray, next_obs: np.ndarray,
             dones: np.ndarray) -> None:
        """
        向经验池中添加一条新的多智能体转移经验。

        Args:
            obs (np.ndarray): 观测，形状为 (num_agents, obs_dim)。
            actions (np.ndarray): 动作，形状为 (num_agents,)。
            rewards (np.ndarray): 奖励，形状为 (num_agents,)。
            next_obs (np.ndarray): 下一时刻的观测，形状为 (num_agents, obs_dim)。
            dones (np.ndarray): 完成标志，形状为 (num_agents,)。
        """
        self.obs[self._ptr] = obs
        self.actions[self._ptr] = actions
        self.rewards[self._ptr] = rewards
        self.next_obs[self._ptr] = next_obs
        self.dones[self._ptr] = dones

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """
        从经验池中随机采样一个批次的经验。

        Args:
            batch_size (int): 需要采样的批次大小。

        Returns:
            Dict[str, torch.Tensor]: 一个包含张量化数据的字典，键包括 "obs", "actions", "rewards", "next_obs", "dones"。
                                     每个张量的形状为 (batch_size, num_agents, ...)。
        """
        if self._size < batch_size:
            return {}  # 或者抛出异常

        indices = np.random.randint(0, self._size, size=batch_size)

        batch = {
            'obs': torch.tensor(self.obs[indices], dtype=torch.float32, device=self.device),
            'actions': torch.tensor(self.actions[indices], dtype=torch.int64, device=self.device),
            'rewards': torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device),
            'next_obs': torch.tensor(self.next_obs[indices], dtype=torch.float32, device=self.device),
            'dones': torch.tensor(self.dones[indices], dtype=torch.float32, device=self.device),
            # bool -> float for loss calc
        }
        return batch