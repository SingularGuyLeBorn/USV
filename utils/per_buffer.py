# FILE: utils/per_buffer.py
# [Module B Core: Prioritized Experience Replay]
# 实现 SumTree 和 PrioritizedBuffer。
# 核心思想：TD Error 越大的样本，被采样的概率越大。

import numpy as np
import torch
import random
from typing import Dict


class SumTree:
    """
    一种高效的数据结构，用于存储优先级并以 O(log N) 复杂度进行采样。
    它是 PER 的基石。
    """

    def __init__(self, capacity):
        self.capacity = capacity
        # 树的节点数 = 2 * capacity - 1
        # parent nodes = capacity - 1
        # leaf nodes = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data_pointer = 0

    def add(self, priority, data_idx):
        tree_idx = self.data_pointer + self.capacity - 1
        self.update(tree_idx, priority)

        self.data_pointer += 1
        if self.data_pointer >= self.capacity:
            self.data_pointer = 0

    def update(self, tree_idx, priority):
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority

        # Propagate change up the tree
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get_leaf(self, v):
        """
        根据数值 v 寻找对应的叶子节点。
        """
        parent_idx = 0
        while True:
            left_child_idx = 2 * parent_idx + 1
            right_child_idx = left_child_idx + 1

            # If we reach bottom, end the search
            if left_child_idx >= len(self.tree):
                leaf_idx = parent_idx
                break

            if v <= self.tree[left_child_idx]:
                parent_idx = left_child_idx
            else:
                v -= self.tree[left_child_idx]
                parent_idx = right_child_idx

        data_idx = leaf_idx - self.capacity + 1
        return leaf_idx, self.tree[leaf_idx], data_idx

    @property
    def total_priority(self):
        return self.tree[0]  # Root node


class PrioritizedReplayBuffer:
    def __init__(self, capacity, obs_dim, action_dim, num_agents, device, alpha=0.6):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.num_agents = num_agents
        self.device = device

        # PER Hyperparameters
        self.alpha = alpha  # 优先级指数 (0 = uniform, 1 = full priority)
        self.tree = SumTree(capacity)

        # Data storage (Standard Buffer)
        self.obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents), dtype=np.int64)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.next_obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, num_agents), dtype=np.float32)

        self._ptr = 0
        self._size = 0
        self.max_priority = 1.0  # 初始最大优先级，保证新样本至少被采样一次

    def __len__(self):
        return self._size

    def push(self, obs, actions, rewards, next_obs, dones):
        # Store data
        self.obs[self._ptr] = obs
        self.actions[self._ptr] = actions
        self.rewards[self._ptr] = rewards
        self.next_obs[self._ptr] = next_obs
        self.dones[self._ptr] = dones

        # Store in SumTree with max_priority
        self.tree.add(self.max_priority, self._ptr)

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size, beta=0.4):
        """
        Returns:
            batch (Dict): 数据批次
            weights (Tensor): 重要性采样权重 (IS Weights)
            tree_idxs (List): 采样到的树节点索引 (用于后续更新优先级)
        """
        if self._size < batch_size:
            return None, None, None

        # 1. Calculate segment for stratified sampling
        segment = self.tree.total_priority / batch_size

        # 2. Sample indices
        batch_idxs = []
        tree_idxs = []
        priorities = []

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            v = random.uniform(a, b)
            idx, p, data_idx = self.tree.get_leaf(v)

            # 安全检查: data_idx 可能越界（浮点误差）
            if data_idx >= self._size:
                data_idx = random.randint(0, self._size - 1)

            tree_idxs.append(idx)
            priorities.append(p)
            batch_idxs.append(data_idx)

        # 3. Calculate IS Weights
        # w_i = (N * P(i)) ^ (-beta) / max_w
        sampling_probs = np.array(priorities) / self.tree.total_priority
        weights = (self._size * sampling_probs) ** (-beta)
        weights /= weights.max()  # Normalize for stability

        weights = torch.tensor(weights, dtype=torch.float32, device=self.device).unsqueeze(1)  # (B, 1)

        # 4. Construct Batch
        batch = {
            'obs': torch.tensor(self.obs[batch_idxs], dtype=torch.float32, device=self.device),
            'actions': torch.tensor(self.actions[batch_idxs], dtype=torch.int64, device=self.device),
            'rewards': torch.tensor(self.rewards[batch_idxs], dtype=torch.float32, device=self.device),
            'next_obs': torch.tensor(self.next_obs[batch_idxs], dtype=torch.float32, device=self.device),
            'dones': torch.tensor(self.dones[batch_idxs], dtype=torch.float32, device=self.device),
        }

        return batch, weights, tree_idxs

    def update_priorities(self, tree_idxs, abs_errors):
        """
        根据新的 TD Error 更新优先级。
        priority = (|TD_error| + epsilon) ^ alpha
        """
        abs_errors += 1e-5  # 防止 0 优先级
        clipped_errors = np.minimum(abs_errors, 1.0)  # 限制最大 Error，防止异常值破坏 SumTree
        ps = np.power(clipped_errors, self.alpha)

        for ti, p in zip(tree_idxs, ps):
            self.tree.update(ti, p)

        self.max_priority = max(self.max_priority, np.max(ps))
# END OF FILE: utils/per_buffer.py