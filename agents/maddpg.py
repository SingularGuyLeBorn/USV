# FILE: agents/maddpg.py
# [Fix Version]: 修复 Critic 初始化参数缺失和 forward 调用参数错误的问题
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any

from models.maddpg_models import Actor, Critic
from utils.replay_buffer import ReplayBuffer


class MADDPG_Agent:
    def __init__(self, agent_params: Dict[str, Any], model_params: Dict[str, Any]):
        self.num_agents = agent_params['num_agents']
        self.obs_dim = agent_params['obs_dim']
        self.action_dim = agent_params['action_dim']

        self.gamma = agent_params['gamma']
        self.tau = agent_params['tau']
        self.batch_size = agent_params['batch_size']
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Actors: 每个 Agent 有独立的 Actor
        self.actors = [
            Actor(self.obs_dim, self.action_dim, model_params['actor']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        self.target_actors = [
            Actor(self.obs_dim, self.action_dim, model_params['actor']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]

        # Critics: 每个 Agent 有独立的 Critic (Centralized Training)
        # 修正: 分别计算 obs 和 action 的总维度
        self.full_obs_dim = self.obs_dim * self.num_agents
        self.full_action_dim = self.action_dim * self.num_agents

        self.critics = [
            Critic(self.full_obs_dim, self.full_action_dim, model_params['critic']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        self.target_critics = [
            Critic(self.full_obs_dim, self.full_action_dim, model_params['critic']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]

        # Optimizers
        self.actor_optimizers = [
            torch.optim.Adam(a.parameters(), lr=agent_params['lr_actor']) for a in self.actors
        ]
        self.critic_optimizers = [
            torch.optim.Adam(c.parameters(), lr=agent_params['lr_critic']) for c in self.critics
        ]

        # Sync weights
        for i in range(self.num_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())

        self.replay_buffer = ReplayBuffer(
            agent_params['buffer_size'],
            self.obs_dim,
            self.action_dim,
            self.num_agents,
            self.device
        )
        self.epsilon = 0.0  # MADDPG uses Gumbel noise, not epsilon-greedy directly

    def select_actions(self, observations: np.ndarray, training: bool = True) -> np.ndarray:
        actions = []
        with torch.no_grad():
            for i in range(self.num_agents):
                obs_t = torch.tensor(observations[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                logits = self.actors[i](obs_t)

                # Apply Action Masking (Softly)
                # obs: [self(6) + ID(N) + team(...) + targets(M*6)]
                self_feats_dim = 6
                id_feats_dim = self.num_agents
                teammate_feats_dim = (self.num_agents - 1) * 3
                target_feats_start_idx = self_feats_dim + id_feats_dim + teammate_feats_dim
                TARGET_FEAT_SIZE = 6
                num_targets = (self.obs_dim - target_feats_start_idx) // TARGET_FEAT_SIZE

                mask = torch.ones_like(logits)
                for j in range(num_targets):
                    alive_flag_idx = target_feats_start_idx + j * TARGET_FEAT_SIZE + 5
                    if alive_flag_idx < self.obs_dim:
                        if observations[i, alive_flag_idx] == 0.0:
                            mask[0, j + 1] = 0.0  # j+1 is action index

                # Mask logits
                logits[mask == 0.0] = -1e9

                if training:
                    # Gumbel-Softmax for exploration
                    action_probs = F.gumbel_softmax(logits, tau=1.0, hard=False)
                    action = torch.argmax(action_probs, dim=1).item()
                else:
                    action = logits.argmax(dim=1).item()

                actions.append(action)
        return np.array(actions, dtype=np.int64)

    def learn(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)
        obs = batch['obs']  # (B, N, Obs_Dim)
        actions = batch['actions']  # (B, N) Indices
        rewards = batch['rewards']  # (B, N)
        next_obs = batch['next_obs']  # (B, N, Obs_Dim)
        dones = batch['dones']  # (B, N)

        # ----------------------------
        # 1. Prepare Joint Inputs
        # ----------------------------
        # Current Actions (One-Hot) for Critic Update
        actions_onehot = F.one_hot(actions, num_classes=self.action_dim).float()

        # Target Actions (Next State) for Target Q
        next_actions_onehot = []
        for i in range(self.num_agents):
            with torch.no_grad():
                target_logits = self.target_actors[i](next_obs[:, i, :])
                # Gumbel Softmax for target policy
                next_act_prob = F.gumbel_softmax(target_logits, tau=0.5, hard=True)
            next_actions_onehot.append(next_act_prob)
        next_actions_onehot = torch.stack(next_actions_onehot, dim=1)

        # Flatten for Critic Input
        # Obs: (B, N * Obs_Dim)
        # Acts: (B, N * Act_Dim)
        flat_obs = obs.reshape(self.batch_size, -1)
        flat_next_obs = next_obs.reshape(self.batch_size, -1)
        flat_actions = actions_onehot.reshape(self.batch_size, -1)
        flat_next_actions = next_actions_onehot.reshape(self.batch_size, -1)

        # 注意: 这里不再拼接，而是保持分离，因为 Critic.forward 接收两个参数
        # critic_input = torch.cat([flat_obs, flat_actions], dim=1)

        total_critic_loss = 0
        total_actor_loss = 0

        for i in range(self.num_agents):
            # ----------------------------
            # 2. Update Critic
            # ----------------------------
            with torch.no_grad():
                # Fix: 传入两个参数
                q_next = self.target_critics[i](flat_next_obs, flat_next_actions)
                y = rewards[:, i].unsqueeze(1) + self.gamma * (1 - dones[:, i].unsqueeze(1)) * q_next

            # Fix: 传入两个参数
            q_val = self.critics[i](flat_obs, flat_actions)
            c_loss = F.mse_loss(q_val, y)

            self.critic_optimizers[i].zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[i].parameters(), 0.5)
            self.critic_optimizers[i].step()
            total_critic_loss += c_loss.item()

            # ----------------------------
            # 3. Update Actor
            # ----------------------------
            curr_pol_logits = self.actors[i](obs[:, i, :])
            curr_pol_out = F.gumbel_softmax(curr_pol_logits, tau=1.0, hard=False)

            # Construct input for critic: [o1...on, a1_detached, ..., ai_grad, ..., an_detached]
            all_pol_actions = []
            for j in range(self.num_agents):
                if i == j:
                    all_pol_actions.append(curr_pol_out)
                else:
                    all_pol_actions.append(actions_onehot[:, j, :].detach())

            flat_pol_actions = torch.cat(all_pol_actions, dim=1).reshape(self.batch_size, -1)

            # Fix: 传入两个参数
            actor_loss = -self.critics[i](flat_obs, flat_pol_actions).mean()

            # Regularization
            actor_loss += (curr_pol_logits ** 2).mean() * 1e-3

            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 0.5)
            self.actor_optimizers[i].step()
            total_actor_loss += actor_loss.item()

            # 4. Soft Update
            self._soft_update(self.target_actors[i], self.actors[i], self.tau)
            self._soft_update(self.target_critics[i], self.critics[i], self.tau)

        return {
            "loss": total_critic_loss / self.num_agents,
            "actor_loss": total_actor_loss / self.num_agents,
            "mean_q": 0.0
        }

    def _soft_update(self, target, source, tau):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def save_model(self, path: str):
        data = {
            'actors': [a.state_dict() for a in self.actors],
            'critics': [c.state_dict() for c in self.critics]
        }
        torch.save(data, path)

    def load_model(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        for i in range(self.num_agents):
            self.actors[i].load_state_dict(ckpt['actors'][i])
            self.critics[i].load_state_dict(ckpt['critics'][i])