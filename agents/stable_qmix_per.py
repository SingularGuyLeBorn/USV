# FILE: agents/stable_qmix_per.py
# [Module A + Module B Integration]
# 架构: StableAgentNet (Tanh + ResNet) + StableMixer
# 训练: Prioritized Experience Replay (PER)
# 特性: 收敛更快，样本利用率更高，方差更小。

import random
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any

from models.stable_qmix_models import StableAgentNet, StableMixer
from utils.per_buffer import PrioritizedReplayBuffer  # [NEW]


class StableQMIX_PER_Agent:
    def __init__(self, agent_params: Dict[str, Any], model_params: Dict[str, Any]):
        self.num_agents = agent_params['num_agents']
        self.obs_dim = agent_params['obs_dim']
        self.action_dim = agent_params['action_dim']
        self.state_dim = self.num_agents * self.obs_dim

        self.gamma = agent_params['gamma']
        self.lr = agent_params['lr']
        self.batch_size = agent_params['batch_size']

        self.use_soft_update = agent_params.get('use_soft_update', True)
        self.tau = agent_params.get('tau', 0.005)
        self.target_update_freq = agent_params.get('target_update_freq', 200)

        # Exploration
        self.epsilon = agent_params['epsilon_start']
        self.epsilon_min = agent_params['epsilon_end']
        self.epsilon_decay_steps = agent_params['epsilon_decay_steps']
        self.epsilon_decay = (self.epsilon - self.epsilon_min) / self.epsilon_decay_steps

        # PER Params
        self.per_alpha = agent_params.get('per_alpha', 0.6)
        self.per_beta = agent_params.get('per_beta_start', 0.4)
        self.per_beta_increment = (1.0 - 0.4) / agent_params.get('per_beta_steps', 500000)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"---------> [Stable-QMIX-PER] Running on DEVICE: {self.device} <---------")

        # Models (Same as Module A)
        hidden_dim = model_params['agent_network']['hidden_dim']
        mix_hidden_dim = model_params['mixing_network']['hidden_dim']

        self.agent_net = StableAgentNet(self.obs_dim, self.action_dim, hidden_dim).to(self.device)
        self.target_agent_net = StableAgentNet(self.obs_dim, self.action_dim, hidden_dim).to(self.device)

        self.mixer = StableMixer(self.num_agents, self.state_dim, mix_hidden_dim).to(self.device)
        self.target_mixer = StableMixer(self.num_agents, self.state_dim, mix_hidden_dim).to(self.device)

        self.params = list(self.agent_net.parameters()) + list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)

        self.target_agent_net.load_state_dict(self.agent_net.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        # [NEW] PER Buffer
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=agent_params['buffer_size'],
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_agents=self.num_agents,
            device=self.device,
            alpha=self.per_alpha
        )
        self.train_step_counter = 0

    def select_actions(self, observations: np.ndarray, training: bool = True) -> np.ndarray:
        # Action selection logic is same as QMIX
        actions = []
        if training:
            if self.epsilon > self.epsilon_min:
                self.epsilon -= self.epsilon_decay
            current_epsilon = max(self.epsilon_min, self.epsilon)
        else:
            current_epsilon = 0.0

        with torch.no_grad():
            obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
            q_values = self.agent_net(obs_tensor)

            self_feats_dim = 6
            id_feats_dim = self.num_agents
            teammate_feats_dim = (self.num_agents - 1) * 3
            target_feats_start_idx = self_feats_dim + id_feats_dim + teammate_feats_dim
            TARGET_FEAT_SIZE = 6
            num_targets = (self.obs_dim - target_feats_start_idx) // TARGET_FEAT_SIZE

            mask = torch.ones_like(q_values)
            for i in range(self.num_agents):
                for j in range(num_targets):
                    alive_flag_idx = target_feats_start_idx + j * TARGET_FEAT_SIZE + 5
                    if alive_flag_idx < self.obs_dim:
                        if observations[i, alive_flag_idx] == 0.0:
                            mask[i, j + 1] = 0.0

            masked_q_values = q_values.clone()
            masked_q_values[mask == 0.0] = -float('inf')

            for i in range(self.num_agents):
                if random.random() < current_epsilon:
                    available_actions = torch.nonzero(mask[i]).squeeze(1).cpu().numpy()
                    if len(available_actions) > 0:
                        action = np.random.choice(available_actions)
                    else:
                        action = 0
                else:
                    action = torch.argmax(masked_q_values[i]).item()
                actions.append(action)

        return np.array(actions, dtype=np.int64)

    def _soft_update(self, target, source, tau):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def learn(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        self.train_step_counter += 1

        # [NEW] PER Beta Annealing
        self.per_beta = min(1.0, self.per_beta + self.per_beta_increment)

        # [NEW] Sample from PER Buffer
        batch, is_weights, tree_idxs = self.replay_buffer.sample(self.batch_size, self.per_beta)

        obs = batch['obs']
        next_obs = batch['next_obs']
        actions = batch['actions'].unsqueeze(-1)
        rewards = batch['rewards'].sum(dim=1, keepdim=True)
        dones = batch['dones'].all(dim=1, keepdim=True).float()

        state = obs.reshape(self.batch_size, -1)
        next_state = next_obs.reshape(self.batch_size, -1)

        # 1. Calc Q_total
        q_evals = self.agent_net(obs)
        q_evals = q_evals.gather(2, actions).squeeze(2)
        q_total_eval = self.mixer(q_evals, state)

        # 2. Calc Target
        with torch.no_grad():
            q_targets_all = self.target_agent_net(next_obs)

            # Masking (Same as QMIX)
            self_feats_dim = 6
            id_feats_dim = self.num_agents
            teammate_feats_dim = (self.num_agents - 1) * 3
            target_feats_start_idx = self_feats_dim + id_feats_dim + teammate_feats_dim
            TARGET_FEAT_SIZE = 6
            num_targets = (self.obs_dim - target_feats_start_idx) // TARGET_FEAT_SIZE

            next_mask = torch.ones_like(q_targets_all)
            for j in range(num_targets):
                alive_flag_idx = target_feats_start_idx + j * TARGET_FEAT_SIZE + 5
                if alive_flag_idx < self.obs_dim:
                    alive_flags = next_obs[:, :, alive_flag_idx]
                    dead_agents_mask = (alive_flags == 0.0)
                    next_mask[:, :, j + 1][dead_agents_mask] = 0.0

            q_targets_all[next_mask == 0.0] = -float('inf')

            max_actions_qvals = self.agent_net(next_obs).clone()
            max_actions_qvals[next_mask == 0.0] = -float('inf')
            max_actions = max_actions_qvals.argmax(dim=2, keepdim=True)

            q_targets = q_targets_all.gather(2, max_actions).squeeze(2)
            q_total_target = self.target_mixer(q_targets, next_state)
            td_target = rewards + self.gamma * (1 - dones) * q_total_target

        # [NEW] Loss Calculation with IS Weights
        # Loss = (y - Q)^2 * IS_Weight
        td_error = (q_total_eval - td_target)
        loss = (td_error.pow(2) * is_weights).mean()  # PER Loss

        self.optimizer.zero_grad()
        loss.backward()

        # Clip Grad
        total_norm = 0.0
        for p in self.params:
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        torch.nn.utils.clip_grad_norm_(self.params, 5.0)
        self.optimizer.step()

        # [NEW] Update Priorities in Buffer
        new_priorities = np.abs(td_error.detach().cpu().numpy()) + 1e-6
        self.replay_buffer.update_priorities(tree_idxs, new_priorities.flatten())

        if self.use_soft_update:
            self._soft_update(self.target_agent_net, self.agent_net, self.tau)
            self._soft_update(self.target_mixer, self.mixer, self.tau)
        else:
            if self.train_step_counter % self.target_update_freq == 0:
                self.target_agent_net.load_state_dict(self.agent_net.state_dict())
                self.target_mixer.load_state_dict(self.mixer.state_dict())

        return {
            "loss": loss.item(),
            "mean_q": q_total_eval.mean().item(),
            "grad_norm": total_norm
        }

    def save_model(self, path: str):
        torch.save({
            'agent': self.agent_net.state_dict(),
            'mixer': self.mixer.state_dict()
        }, path)

    def load_model(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.agent_net.load_state_dict(ckpt['agent'])
        self.mixer.load_state_dict(ckpt['mixer'])
# END OF FILE: agents/stable_qmix_per.py