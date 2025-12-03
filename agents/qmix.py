# FILE: agents/qmix.py
# [Final Version - Team Sighted]:
# 1. 适配了 env.py 中新的观测空间，修正了动作屏蔽的索引计算。
# 2. 保持了之前所有关键修复：rewards.sum(), 评估噪声, DDQN屏蔽。
import random
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any

from models.qmix_models import QMIXAgentNet, QMIXMixer
from utils.replay_buffer import ReplayBuffer


class QMIX_Agent:
    def __init__(self, agent_params: Dict[str, Any], model_params: Dict[str, Any]):
        self.num_agents = agent_params['num_agents']
        self.obs_dim = agent_params['obs_dim']
        self.action_dim = agent_params['action_dim']
        # 在QMIX中，全局状态通常是所有Agent局部观测的拼接
        self.state_dim = self.num_agents * self.obs_dim

        self.gamma = agent_params['gamma']
        self.lr = agent_params['lr']
        self.target_update_freq = agent_params['target_update_freq']
        self.batch_size = agent_params['batch_size']

        self.epsilon = agent_params['epsilon_start']
        self.epsilon_min = agent_params['epsilon_end']
        self.epsilon_decay = (self.epsilon - self.epsilon_min) / agent_params['epsilon_decay_steps']

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.agent_net = QMIXAgentNet(self.obs_dim, self.action_dim, model_params['agent_network']['hidden_dim']).to(
            self.device)
        self.target_agent_net = QMIXAgentNet(self.obs_dim, self.action_dim,
                                             model_params['agent_network']['hidden_dim']).to(self.device)

        self.mixer = QMIXMixer(self.num_agents, self.state_dim, model_params['mixing_network']['hidden_dim']).to(
            self.device)
        self.target_mixer = QMIXMixer(self.num_agents, self.state_dim, model_params['mixing_network']['hidden_dim']).to(
            self.device)

        self.params = list(self.agent_net.parameters()) + list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)

        self.target_agent_net.load_state_dict(self.agent_net.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        self.replay_buffer = ReplayBuffer(
            capacity=agent_params['buffer_size'],
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_agents=self.num_agents,
            device=self.device
        )
        self.train_step_counter = 0

    def select_actions(self, observations: np.ndarray, training: bool = True) -> np.ndarray:
        actions = []
        if training:
            self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

        with torch.no_grad():
            obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
            q_values = self.agent_net(obs_tensor)

            # [CRITICAL ADAPTATION] 动作屏蔽索引修正
            # obs = [self(5), teammates((N-1)*3), targets(M*5)]
            self_feats_dim = 5
            teammate_feats_dim = (self.num_agents - 1) * 3
            target_feats_start_idx = self_feats_dim + teammate_feats_dim
            num_targets = (self.obs_dim - target_feats_start_idx) // 5

            mask = torch.ones_like(q_values)
            for i in range(self.num_agents):
                for j in range(num_targets):
                    # alive flag is the 5th element (index 4) in each target's feature block
                    alive_flag_idx = target_feats_start_idx + j * 5 + 4
                    if observations[i, alive_flag_idx] == 0.0:
                        mask[i, j + 1] = 0.0  # Action j+1 corresponds to target j

            masked_q_values = q_values.clone()
            masked_q_values[mask == 0.0] = -float('inf')

            for i in range(self.num_agents):
                if training and random.random() < self.epsilon:
                    available_actions = torch.nonzero(mask[i]).squeeze(1).cpu().numpy()
                    action = np.random.choice(available_actions)
                else:
                    if not training:
                        noise = torch.rand_like(masked_q_values[i]) * 1e-6
                        action = torch.argmax(masked_q_values[i] + noise).item()
                    else:
                        action = torch.argmax(masked_q_values[i]).item()
                actions.append(action)

        return np.array(actions, dtype=np.int64)

    def learn(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        self.train_step_counter += 1
        batch = self.replay_buffer.sample(self.batch_size)

        obs = batch['obs']
        next_obs = batch['next_obs']
        actions = batch['actions'].unsqueeze(-1)
        rewards = batch['rewards'].sum(dim=1, keepdim=True)
        dones = batch['dones'].all(dim=1, keepdim=True).float()

        state = obs.reshape(self.batch_size, -1)
        next_state = next_obs.reshape(self.batch_size, -1)

        q_evals = self.agent_net(obs)
        q_evals = q_evals.gather(2, actions).squeeze(2)
        q_total_eval = self.mixer(q_evals, state)

        with torch.no_grad():
            q_targets_all = self.target_agent_net(next_obs)

            # [CRITICAL ADAPTATION] next_obs 动作屏蔽索引修正
            self_feats_dim = 5
            teammate_feats_dim = (self.num_agents - 1) * 3
            target_feats_start_idx = self_feats_dim + teammate_feats_dim
            num_targets = (self.obs_dim - target_feats_start_idx) // 5

            next_mask = torch.ones_like(q_targets_all)
            for j in range(num_targets):
                alive_flag_idx = target_feats_start_idx + j * 5 + 4
                alive_flags = next_obs[:, :, alive_flag_idx]  # Shape: (batch_size, num_agents)
                dead_agents_mask = (alive_flags == 0.0)
                next_mask[:, :, j + 1][dead_agents_mask] = 0.0

            q_targets_all[next_mask == 0.0] = -float('inf')

            # DDQN
            max_actions_qvals = self.agent_net(next_obs).clone()
            max_actions_qvals[next_mask == 0.0] = -float('inf')
            max_actions = max_actions_qvals.argmax(dim=2, keepdim=True)

            q_targets = q_targets_all.gather(2, max_actions).squeeze(2)
            q_total_target = self.target_mixer(q_targets, next_state)
            td_target = rewards + self.gamma * (1 - dones) * q_total_target

        loss = F.mse_loss(q_total_eval, td_target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 10.0)
        self.optimizer.step()

        if self.train_step_counter % self.target_update_freq == 0:
            self.target_agent_net.load_state_dict(self.agent_net.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())

        return {"loss": loss.item(), "mean_q": q_total_eval.mean().item()}

    def save_model(self, path: str):
        torch.save({
            'agent': self.agent_net.state_dict(),
            'mixer': self.mixer.state_dict()
        }, path)

    def load_model(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.agent_net.load_state_dict(ckpt['agent'])
        self.mixer.load_state_dict(ckpt['mixer'])

# END OF FILE: agents/qmix.py