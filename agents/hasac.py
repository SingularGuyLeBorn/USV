# FILE: agents/hasac.py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from typing import Dict, Any, List

from models.hasac_models import UtilityActor, AttentionCritic
from utils.replay_buffer import ReplayBuffer


class HA_SAC_Agent:
    def __init__(self, agent_params: Dict[str, Any], model_params: Dict[str, Any]):
        self.num_agents = agent_params['num_agents']
        self.num_targets = agent_params['num_targets']
        self.obs_dim = agent_params['obs_dim']
        self.action_dim = agent_params['action_dim']

        self.gamma = agent_params['gamma']
        self.alpha = agent_params['alpha']
        self.tau = agent_params['tau']
        self.lr = agent_params['lr']
        self.batch_size = agent_params['batch_size']
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Actor: Utility Network (Independent per agent or Shared)
        # 这里使用共享权重的 Utility Network
        self.actor = UtilityActor(self.obs_dim, self.num_targets, model_params['hidden_dim']).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr)

        # Critics (Double Q)
        full_obs_dim = self.num_agents * self.obs_dim
        full_act_dim = self.num_agents * self.action_dim

        self.critic1 = AttentionCritic(full_obs_dim, full_act_dim, model_params['hidden_dim']).to(self.device)
        self.critic2 = AttentionCritic(full_obs_dim, full_act_dim, model_params['hidden_dim']).to(self.device)
        self.target_critic1 = AttentionCritic(full_obs_dim, full_act_dim, model_params['hidden_dim']).to(self.device)
        self.target_critic2 = AttentionCritic(full_obs_dim, full_act_dim, model_params['hidden_dim']).to(self.device)

        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=self.lr
        )

        # Sync targets
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.replay_buffer = ReplayBuffer(agent_params['buffer_size'], self.obs_dim, self.action_dim, self.num_agents,
                                          self.device)
        self.epsilon = 0.0  # SAC 不需要 epsilon

    def select_actions(self, observations: np.ndarray, training: bool = True) -> np.ndarray:
        """
        HA-SAC 的核心执行逻辑:
        1. 神经网络输出 Utility Matrix。
        2. 如果是 Training，使用 Gumbel-Softmax 或 Categorical 采样进行探索。
        3. 如果是 Eval，构建 Cost Matrix 并运行 匈牙利算法 (Hungarian Algorithm)。
        """
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)  # (M, D)

        with torch.no_grad():
            utility_logits = self.actor(obs_tensor)  # (M, N+1)

        if training:
            # 训练阶段：保持探索，使用 Softmax 采样
            probs = F.softmax(utility_logits, dim=1)
            dist = torch.distributions.Categorical(probs)
            actions = dist.sample().cpu().numpy()
            return actions
        else:
            # 评估阶段：运筹优化 (Hungarian Algorithm)
            # 1. 构造 Cost Matrix (Cost = -Utility)
            # 注意：Hungarian 只能处理 M x M，我们的 N+1 通常不等于 M
            # 这里的简化处理：只对 1~N (目标) 进行分配，0 (待机) 作为 fallback

            # 提取针对目标的 Utility (去除待机动作 0)
            # utility_targets: (M, N)
            utility_targets = utility_logits[:, 1:].cpu().numpy()

            # 填充或截断以匹配方阵 (可选，或者直接用 linear_sum_assignment 处理非方阵)
            cost_matrix = -utility_targets

            # 使用匈牙利算法求解
            # row_ind: agent_idx, col_ind: target_idx (0~N-1)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            # 构建最终动作数组 (默认全待机 0)
            final_actions = np.zeros(self.num_agents, dtype=np.int64)

            # 填入分配结果
            for r, c in zip(row_ind, col_ind):
                # 动作 ID = target_idx + 1
                final_actions[r] = c + 1

            return final_actions

    def learn(self) -> Dict[str, float]:
        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)
        obs = batch['obs']  # (B, M, D)
        actions = batch['actions']  # (B, M)
        rewards = batch['rewards']  # (B, M)
        next_obs = batch['next_obs']
        dones = batch['dones']

        # Flatten inputs for Critic
        full_obs = obs.reshape(self.batch_size, -1)
        full_next_obs = next_obs.reshape(self.batch_size, -1)
        actions_onehot = F.one_hot(actions, self.action_dim).float().reshape(self.batch_size, -1)

        # --- 1. Critic Update ---
        with torch.no_grad():
            # Target Actions (from Actor)
            # SAC: Sample next action from policy + Entropy
            next_logits = self.actor(next_obs)  # (B, M, A)
            next_probs = F.softmax(next_logits, dim=2)
            next_log_probs = torch.log(next_probs + 1e-8)

            # Discrete SAC Target computation is tricky.
            # E[Q - alpha * log_pi]
            # 这里简化为：取概率加权的 Value

            # Critic Takes (State, Full Action). We need to sample full actions?
            # 简易版 Discrete SAC:
            # Q_target = sum_a ( pi(a|s') * [ min(Q_targ(s', a)) - alpha * log_pi(a|s') ] )
            # 由于这是多智能体，联合动作空间爆炸。
            # 我们这里使用 Gumbel Softmax 采样联合动作来估算。

            next_actions_onehot = F.gumbel_softmax(next_logits, tau=1.0, hard=True)
            next_actions_flat = next_actions_onehot.reshape(self.batch_size, -1)

            q1_target = self.target_critic1(full_next_obs, next_actions_flat)
            q2_target = self.target_critic2(full_next_obs, next_actions_flat)
            min_q_target = torch.min(q1_target, q2_target)

            # Entropy term (mean over agents)
            entropy = -torch.sum(next_probs * next_log_probs, dim=2).mean(dim=1, keepdim=True)

            y = rewards.mean(dim=1, keepdim=True) + self.gamma * (1 - dones.float().mean(dim=1, keepdim=True)) * (
                        min_q_target + self.alpha * entropy)

        q1 = self.critic1(full_obs, actions_onehot)
        q2 = self.critic2(full_obs, actions_onehot)

        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- 2. Actor Update ---
        # Actor maximize: Q(s, a_sample) - alpha * log_pi(a_sample)
        # Reparameterization trick using Gumbel Softmax

        curr_logits = self.actor(obs)  # (B, M, A)
        curr_actions_soft = F.gumbel_softmax(curr_logits, tau=1.0, hard=False)
        curr_actions_flat = curr_actions_soft.reshape(self.batch_size, -1)

        # Q value for differentiable action
        q_actor = self.critic1(full_obs, curr_actions_flat)

        # Entropy
        curr_probs = F.softmax(curr_logits, dim=2)
        curr_log_probs = torch.log(curr_probs + 1e-8)
        entropy_loss = torch.sum(curr_probs * curr_log_probs, dim=2).mean()  # Minimize neg entropy -> Maximize entropy

        actor_loss = -q_actor.mean() + self.alpha * entropy_loss

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # --- 3. Soft Update ---
        self._soft_update(self.target_critic1, self.critic1, self.tau)
        self._soft_update(self.target_critic2, self.critic2, self.tau)

        return {"loss": critic_loss.item(), "actor_loss": actor_loss.item(), "mean_q": q1.mean().item()}

    def _soft_update(self, target, source, tau):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def save_model(self, path: str):
        torch.save(self.actor.state_dict(), path)  # Save Actor primarily

    def load_model(self, path: str):
        self.actor.load_state_dict(torch.load(path, map_location=self.device))
# END OF FILE: agents/hasac.py