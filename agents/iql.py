# -*- coding: utf-8 -*-
"""
IQL (Independent Q-Learning) 算法实现 - 重构版
核心逻辑：
1. 每个 Agent 独立运行一个 DQN。
2. 目标：最大化累积奖励 (Reward)。
3. 手段：最小化 TD 误差 (Loss)。
"""
import random
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Tuple

from models.iql_models import Q_Network
from utils.replay_buffer import ReplayBuffer


class IQL_Agent:
    def __init__(self, agent_params: Dict[str, Any], model_params: Dict[str, Any]):
        self.num_agents = agent_params['num_agents']
        self.obs_dim = agent_params['obs_dim']
        self.action_dim = agent_params['action_dim']

        # 超参数
        self.gamma = agent_params['gamma']  # 远见程度 (0.99 意味着看重未来)
        self.lr = agent_params['lr']
        self.target_update_freq = agent_params['target_update_freq']
        self.batch_size = agent_params['batch_size']

        # 探索策略 (Epsilon-Greedy)
        self.epsilon = agent_params['epsilon_start']
        self.epsilon_min = agent_params['epsilon_end']
        self.epsilon_decay = (self.epsilon - self.epsilon_min) / agent_params['epsilon_decay_steps']

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. 策略网络 (评估当前动作好坏)
        self.q_networks = [
            Q_Network(self.obs_dim, self.action_dim, model_params['q_network']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        # 2. 目标网络 (提供稳定的学习目标)
        self.target_q_networks = [
            Q_Network(self.obs_dim, self.action_dim, model_params['q_network']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]

        # 优化器
        self.optimizers = [
            torch.optim.Adam(net.parameters(), lr=self.lr) for net in self.q_networks
        ]

        # 同步权重
        for i in range(self.num_agents):
            self.target_q_networks[i].load_state_dict(self.q_networks[i].state_dict())

        # 经验池
        self.replay_buffer = ReplayBuffer(
            capacity=agent_params['buffer_size'],
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_agents=self.num_agents,
            device=self.device
        )

        self.train_step_counter = 0

    def select_actions(self, observations: np.ndarray, training: bool = True) -> np.ndarray:
        """
        动作选择：在训练时使用 Epsilon-Greedy 进行探索，评估时完全贪婪。
        """
        actions = []

        # 衰减 Epsilon (仅在训练模式)
        if training:
            self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        with torch.no_grad():
            for i in range(self.num_agents):
                # 随机探索
                if training and random.random() < self.epsilon:
                    action = random.randint(0, self.action_dim - 1)
                else:
                    # 贪婪选择：选 Q 值最大的动作
                    obs_tensor = torch.tensor(observations[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                    q_values = self.q_networks[i](obs_tensor)
                    action = q_values.argmax(dim=1).item()
                actions.append(action)

        return np.array(actions, dtype=np.int64)

    def learn(self) -> Dict[str, float]:
        """
        核心训练步骤：更新 Q 网络
        Returns:
            metrics (dict): 包含 loss 和 平均 Q 值
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}

        self.train_step_counter += 1
        batch = self.replay_buffer.sample(self.batch_size)

        total_loss = 0.0
        total_q = 0.0

        for i in range(self.num_agents):
            # 取出数据
            obs = batch['obs'][:, i, :]
            action = batch['actions'][:, i].unsqueeze(1)
            reward = batch['rewards'][:, i].unsqueeze(1)
            next_obs = batch['next_obs'][:, i, :]
            done = batch['dones'][:, i].unsqueeze(1)

            # --- 1. 计算目标 Q 值 (Target) ---
            # Q_target = r + gamma * max(Q_target(s'))
            with torch.no_grad():
                next_q_values = self.target_q_networks[i](next_obs).max(1)[0].unsqueeze(1)
                # Bellman Equation
                td_target = reward + self.gamma * next_q_values * (1 - done)

            # --- 2. 计算当前 Q 值 (Prediction) ---
            # Q_pred = Q(s, a)
            current_q_values = self.q_networks[i](obs).gather(1, action)

            # --- 3. 计算误差 (Loss) ---
            loss = F.mse_loss(current_q_values, td_target)

            # --- 4. 反向传播 ---
            self.optimizers[i].zero_grad()
            loss.backward()
            # 梯度裁剪 (防止梯度爆炸)
            torch.nn.utils.clip_grad_norm_(self.q_networks[i].parameters(), 10.0)
            self.optimizers[i].step()

            total_loss += loss.item()
            total_q += current_q_values.mean().item()

        # --- 5. 软更新/硬更新目标网络 ---
        if self.train_step_counter % self.target_update_freq == 0:
            self._update_targets()

        return {
            "loss": total_loss / self.num_agents,
            "mean_q": total_q / self.num_agents
        }

    def _update_targets(self) -> None:
        for i in range(self.num_agents):
            self.target_q_networks[i].load_state_dict(self.q_networks[i].state_dict())

    def save_model(self, path: str):
        state_dicts = [net.state_dict() for net in self.q_networks]
        torch.save(state_dicts, path)

    def load_model(self, path: str):
        state_dicts = torch.load(path, map_location=self.device)
        for i, net in enumerate(self.q_networks):
            net.load_state_dict(state_dicts[i])