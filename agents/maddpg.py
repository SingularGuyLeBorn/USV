# FILE: agents/maddpg.py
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

        # 初始化每个智能体的 Actor (Independent)
        self.actors = [
            Actor(self.obs_dim, self.action_dim, model_params['actor']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        self.target_actors = [
            Actor(self.obs_dim, self.action_dim, model_params['actor']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        self.actor_optimizers = [
            torch.optim.Adam(a.parameters(), lr=agent_params['lr_actor']) for a in self.actors
        ]

        # 初始化每个智能体的 Critic (Centralized, but distinct weights for flexibility)
        # Full input dims
        self.full_obs_dim = self.num_agents * self.obs_dim
        self.full_action_dim = self.num_agents * self.action_dim

        self.critics = [
            Critic(self.full_obs_dim, self.full_action_dim, model_params['critic']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        self.target_critics = [
            Critic(self.full_obs_dim, self.full_action_dim, model_params['critic']['hidden_dims']).to(self.device)
            for _ in range(self.num_agents)
        ]
        self.critic_optimizers = [
            torch.optim.Adam(c.parameters(), lr=agent_params['lr_critic']) for c in self.critics
        ]

        # Sync weights
        for i in range(self.num_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())

        self.replay_buffer = ReplayBuffer(agent_params['buffer_size'], self.obs_dim, self.action_dim, self.num_agents,
                                          self.device)
        self.epsilon = 1.0  # 只有 select_actions 用不到, Gumbel handle exploration

    def select_actions(self, observations: np.ndarray, training: bool = True) -> np.ndarray:
        actions = []
        with torch.no_grad():
            for i in range(self.num_agents):
                obs_t = torch.tensor(observations[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                logits = self.actors[i](obs_t)

                if training:
                    # Gumbel-Softmax Sampling (Hard=True returns one-hot)
                    action_onehot = F.gumbel_softmax(logits, tau=1.0, hard=True)
                    action = action_onehot.argmax(dim=1).item()
                else:
                    action = logits.argmax(dim=1).item()
                actions.append(action)
        return np.array(actions, dtype=np.int64)

    def learn(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)

        obs = batch['obs']  # (B, N, D_o)
        actions = batch['actions']  # (B, N) - indices
        rewards = batch['rewards']  # (B, N)
        next_obs = batch['next_obs']  # (B, N, D_o)
        dones = batch['dones']  # (B, N)

        # 准备 Critic 输入的全局状态
        full_obs = obs.reshape(self.batch_size, -1)
        full_next_obs = next_obs.reshape(self.batch_size, -1)

        # 将动作索引转为 One-Hot (用于 Critic 输入)
        actions_onehot = F.one_hot(actions, num_classes=self.action_dim).float().reshape(self.batch_size, -1)

        # --- 1. 更新 Critic ---
        # 计算 Target Actions (Next state -> Target Actor -> Gumbel)
        target_actions_next = []
        for i in range(self.num_agents):
            logits_next = self.target_actors[i](next_obs[:, i, :])
            # 训练时也可以加噪音，这里简化直接取 soft prob 或 gumbel
            # 为了稳定，DDPG 通常直接用 argmax 或者 soft expectation
            # 这里用 Gumbel Softmax (Hard=False) 近似期望
            act_next = F.gumbel_softmax(logits_next, tau=1.0, hard=False)
            target_actions_next.append(act_next)

        target_actions_next = torch.cat(target_actions_next, dim=1)  # (B, N*A_dim)

        total_critic_loss = 0
        total_actor_loss = 0

        for i in range(self.num_agents):
            # Target Q
            with torch.no_grad():
                target_q = self.target_critics[i](full_next_obs, target_actions_next)
                y = rewards[:, i].unsqueeze(1) + self.gamma * (1 - dones[:, i].unsqueeze(1)) * target_q

            # Current Q
            current_q = self.critics[i](full_obs, actions_onehot)
            c_loss = F.mse_loss(current_q, y)

            self.critic_optimizers[i].zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[i].parameters(), 0.5)
            self.critic_optimizers[i].step()
            total_critic_loss += c_loss.item()

            # --- 2. 更新 Actor ---
            # Actor loss = -Q(s, a_new)
            # 重新计算当前 Actor 的动作 (需保持梯度)
            curr_pol_logits = self.actors[i](obs[:, i, :])
            curr_pol_action = F.gumbel_softmax(curr_pol_logits, tau=1.0, hard=False)  # Soft differentiable

            # 构造输入给 Critic 的动作向量 (其他 agent 动作 detached，只优化当前 agent)
            # 需要重新组合： [a_1_detached, ..., a_i_grad, ..., a_n_detached]
            # 这是一个简化的实现，为了 batch 计算方便，我们使用 detached 的 one-hot actions 替换掉当前位
            # 但这并不完全准确（应该用其他 agent 的当前 policy），但在 MADDPG 变种中很常见

            # 更严谨的做法：
            all_pol_actions = []
            for j in range(self.num_agents):
                if i == j:
                    all_pol_actions.append(curr_pol_action)
                else:
                    # 其他 agent 使用当前的 policy 产生的动作，但对 actor i 来说是环境的一部分，detach
                    with torch.no_grad():
                        other_logits = self.actors[j](obs[:, j, :])
                        other_act = F.gumbel_softmax(other_logits, tau=1.0, hard=False)
                    all_pol_actions.append(other_act)

            full_pol_action_input = torch.cat(all_pol_actions, dim=1)

            actor_loss = -self.critics[i](full_obs, full_pol_action_input).mean()

            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 0.5)
            self.actor_optimizers[i].step()

            total_actor_loss += actor_loss.item()

        # --- 3. 软更新 ---
        for i in range(self.num_agents):
            self._soft_update(self.target_actors[i], self.actors[i], self.tau)
            self._soft_update(self.target_critics[i], self.critics[i], self.tau)

        return {
            "loss": total_critic_loss / self.num_agents,
            "actor_loss": total_actor_loss / self.num_agents,
            "mean_q": 0.0  # Placeholder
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
# END OF FILE: agents/maddpg.py