# FILE: utils/balanced_buffer.py
# [Module B Replacement: Balanced Replay Buffer]
# 替代 PER。维护两个独立的 Buffer：成功经验池和失败经验池。
# 采样时强制按比例混合，确保每个 Batch 都能学到成功的轨迹。

import numpy as np
import torch
import random


class SimpleBuffer:
    """基础的循环队列 Buffer"""

    def __init__(self, capacity, obs_dim, num_agents):
        self.capacity = capacity
        self.obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents), dtype=np.int64)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.next_obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, num_agents), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def push(self, obs, actions, rewards, next_obs, dones):
        self.obs[self._ptr] = obs
        self.actions[self._ptr] = actions
        self.rewards[self._ptr] = rewards
        self.next_obs[self._ptr] = next_obs
        self.dones[self._ptr] = dones
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample_indices(self, batch_size):
        if self._size == 0: return []
        return np.random.randint(0, self._size, size=batch_size)

    def get_batch(self, indices, device):
        return {
            'obs': torch.tensor(self.obs[indices], dtype=torch.float32, device=device),
            'actions': torch.tensor(self.actions[indices], dtype=torch.int64, device=device),
            'rewards': torch.tensor(self.rewards[indices], dtype=torch.float32, device=device),
            'next_obs': torch.tensor(self.next_obs[indices], dtype=torch.float32, device=device),
            'dones': torch.tensor(self.dones[indices], dtype=torch.float32, device=device),
        }


class BalancedReplayBuffer:
    def __init__(self, capacity, obs_dim, action_dim, num_agents, device, success_ratio=0.2):
        self.device = device
        self.success_ratio = success_ratio  # 采样时包含多少比例的成功样本

        # 将容量分为两部分，大部分给普通样本，小部分给成功样本（因为成功本身就少）
        # 但实际上我们可以让两个 buffer 一样大，只在采样时控制比例
        self.success_buffer = SimpleBuffer(capacity // 2, obs_dim, num_agents)
        self.fail_buffer = SimpleBuffer(capacity, obs_dim, num_agents)  # 失败/普通样本多

    def __len__(self):
        return self.success_buffer._size + self.fail_buffer._size

    def push(self, obs, actions, rewards, next_obs, dones, is_success_episode):
        """
        is_success_episode: bool, 标记当前这一步是否属于一个成功的 Episode。
        注意：通常我们是在 Episode 结束时才知道是否成功。
        这里的实现假设调用者会缓存一整局的数据，然后根据结果分发到不同的 push。
        """
        # 简化版：我们只看单步 Reward 是否很高？不准确。
        # 正确做法：Trainer 需要改写，不再是一步步 push，而是一局局 push。
        # 暂时妥协：如果 total_reward > 阈值，或者 info['is_success']，则存入 success_buffer

        # 这里我们需要 Trainer 配合。暂且假设 Trainer 会传入 is_success 标志。
        if is_success_episode:
            self.success_buffer.push(obs, actions, rewards, next_obs, dones)
        else:
            self.fail_buffer.push(obs, actions, rewards, next_obs, dones)

    def sample(self, batch_size):
        # 1. 确定采样数量
        n_success = int(batch_size * self.success_ratio)
        n_fail = batch_size - n_success

        # 2. 处理冷启动：如果 Success Buffer 为空，全从 Fail 采
        if self.success_buffer._size < n_success:
            n_fail += (n_success - self.success_buffer._size)
            n_success = self.success_buffer._size

        # 3. 采样索引
        idx_s = self.success_buffer.sample_indices(n_success)
        idx_f = self.fail_buffer.sample_indices(n_fail)

        # 4. 获取数据并拼接
        batch_s = self.success_buffer.get_batch(idx_s, self.device) if len(idx_s) > 0 else None
        batch_f = self.fail_buffer.get_batch(idx_f, self.device)

        if batch_s is None:
            return batch_f

        # Concatenate
        batch = {}
        for key in batch_f.keys():
            batch[key] = torch.cat([batch_s[key], batch_f[key]], dim=0)

        return batch
# END OF FILE: utils/balanced_buffer.py