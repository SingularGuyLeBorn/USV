# FILE: env/usv_env.py
# -*- coding: utf-8 -*-
"""
基于 Gymnasium 的自定义多智能体强化学习环境
[Complexity Update]:
1. 支持多区域、差异化的高耗能区 (High Cost Regions)。
2. 观测空间升级：Agent 现在能感知当前区域的"能耗强度"。
"""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, List, Optional
import matplotlib.pyplot as plt


class USVTaskAllocationEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config: Dict[str, Any]):
        super(USVTaskAllocationEnv, self).__init__()

        self.cfg = config['params']
        self.reward_cfg = config['reward']

        self.map_size = self.cfg['map_size']
        self.num_agents = self.cfg['num_agents']
        self.num_targets = self.cfg['num_targets']

        self.max_steps = self.cfg.get('max_steps', 400)
        self.attack_range = self.cfg.get('attack_range', 100.0)

        # [UPDATE] 读取复杂的高耗能区域配置
        # 格式: List of [x1, x2, y1, y2, cost_factor]
        self.high_cost_regions = self.cfg.get('high_cost_regions', [])

        self.action_space = spaces.Discrete(self.num_targets + 1)

        self_feats_dim = 6
        id_feats_dim = self.num_agents
        teammate_feats_dim = (self.num_agents - 1) * 3
        target_feats_dim = self.num_targets * 6

        self.obs_dim = self_feats_dim + id_feats_dim + teammate_feats_dim + target_feats_dim

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self.agents = []
        self.targets = []
        self.alive_count = 0
        self.current_step = 0
        self.prev_potentials = np.zeros(self.num_agents)

        self.render_mode = config.get('render', {}).get('mode', 'human')
        self.fig, self.ax = None, None

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[
        np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0

        self.agents = []
        self.targets = []

        # Init Agents
        for i in range(self.num_agents):
            agent = {
                'id': i,
                'pos': self.np_random.uniform(0, self.map_size * 0.2, size=2),
                'speed': self.np_random.uniform(*self.cfg['agent_speed_range']),
                'power': self.np_random.uniform(*self.cfg['agent_combat_power']),
                'assigned_target': 0
            }
            self.agents.append(agent)

        # Init Targets
        for i in range(self.num_targets):
            target = {
                'id': i + 1,
                'pos': self.np_random.uniform(self.map_size * 0.5, self.map_size, size=2),
                'resistance': self.np_random.uniform(*self.cfg['target_resistance']),
                'alive': True
            }
            self.targets.append(target)

        self.alive_count = self.num_targets
        self.prev_potentials = self._compute_all_potentials()

        return self._get_observations(), {}

    def _compute_all_potentials(self) -> np.ndarray:
        potentials = np.zeros(self.num_agents)
        alive_targets = [t for t in self.targets if t['alive']]
        if not alive_targets:
            return potentials
        for i, agent in enumerate(self.agents):
            dists = [np.linalg.norm(agent['pos'] - t['pos']) for t in alive_targets]
            min_dist = min(dists)
            potentials[i] = - (min_dist / self.map_size)
        return potentials

    def _get_cost_multiplier(self, pos: np.ndarray) -> float:
        """
        计算当前位置的能耗倍率。
        如果处于多个区域重叠处，取最大倍率。
        """
        x, y = pos
        max_cost = 1.0

        for region in self.high_cost_regions:
            # region: [x_min, x_max, y_min, y_max, cost_val]
            # 兼容旧配置(防错): 如果只有4个数，默认cost=1.5
            if len(region) == 4:
                r_cost = 1.5
                x1, x2, y1, y2 = region
            else:
                x1, x2, y1, y2, r_cost = region

            if x1 <= x <= x2 and y1 <= y <= y2:
                max_cost = max(max_cost, float(r_cost))

        return max_cost

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        self.current_step += 1
        rewards = np.zeros(self.num_agents, dtype=np.float32)

        for i, agent in enumerate(self.agents):
            agent['assigned_target'] = actions[i]

        # 1. Survival Pressure
        rewards += self.reward_cfg.get('time_penalty', -0.01)

        # 2. Movement & PBRS
        move_cost_factor = self.reward_cfg.get('energy_move_cost', 0.0)
        for i, agent in enumerate(self.agents):
            action = agent['assigned_target']
            if action == 0:
                rewards[i] += self.reward_cfg.get('standby_penalty', -0.2)
            else:
                target_idx = action - 1
                if 0 <= target_idx < self.num_targets:
                    target = self.targets[target_idx]
                    if target['alive']:
                        direction = target['pos'] - agent['pos']
                        dist = np.linalg.norm(direction)
                        if dist > 0:
                            direction /= dist
                            move_step = min(dist, agent['speed'])
                            agent['pos'] += direction * move_step

                            # [UPDATE] 动态获取当前区域的能耗倍率
                            cost_mult = self._get_cost_multiplier(agent['pos'])

                            # 能量消耗 = 基础消耗 * 速度因子 * 区域倍率
                            rewards[i] -= (agent['speed'] / 30.0) * move_cost_factor * cost_mult
                    else:
                        rewards[i] += -0.2
                else:
                    rewards[i] += -0.2

        # PBRS Calculation
        gamma = 0.99
        curr_potentials = self._compute_all_potentials()
        shaping_rewards = gamma * curr_potentials - self.prev_potentials
        pbrs_scale = self.reward_cfg.get('pbrs_scale', 5.0)
        rewards += shaping_rewards * pbrs_scale
        self.prev_potentials = curr_potentials

        # 3. Combat
        target_attacks = {j: 0.0 for j in range(self.num_targets)}
        target_attackers = {j: [] for j in range(self.num_targets)}

        damage_scale = self.reward_cfg.get('damage_scale', 0.2)
        lock_on_bonus = self.reward_cfg.get('lock_on_bonus', 0.02)

        for i, agent in enumerate(self.agents):
            tid = agent['assigned_target']
            if tid > 0:
                t_idx = tid - 1
                target = self.targets[t_idx]
                if target['alive']:
                    dist = np.linalg.norm(agent['pos'] - target['pos'])
                    if dist <= self.attack_range:
                        rewards[i] += lock_on_bonus
                        rewards[i] += (agent['power'] / 10.0) * damage_scale
                        rewards[i] -= 0.01
                        target_attacks[t_idx] += agent['power']
                        target_attackers[t_idx].append(i)

        # 4. Success & Cooperation
        team_focus_bonus = self.reward_cfg.get('team_focus_bonus', 0.1)
        kill_bonus = self.reward_cfg.get('kill_bonus', 50.0)
        all_kill_bonus = self.reward_cfg.get('all_kill_bonus', 200.0)

        alive_before = self.alive_count

        # Focus Fire Bonus
        for t_idx, attackers in target_attackers.items():
            if len(attackers) > 1 and self.targets[t_idx]['alive']:
                focus_reward = (len(attackers) - 1) * team_focus_bonus
                for ag_idx in attackers:
                    rewards[ag_idx] += focus_reward

        # Kill Logic
        mission_rewards = np.zeros(self.num_agents)
        for t_idx, total_power in target_attacks.items():
            target = self.targets[t_idx]
            if target['alive'] and total_power >= target['resistance'] - 1e-6:
                target['alive'] = False
                self.alive_count -= 1

                if len(target_attackers[t_idx]) > 0:
                    for agent_idx in target_attackers[t_idx]:
                        mission_rewards[agent_idx] += kill_bonus

        # All Kill Logic
        if alive_before > 0 and self.alive_count == 0:
            mission_rewards += all_kill_bonus
            self.prev_potentials[:] = 0.0

        rewards += mission_rewards

        terminated = (self.alive_count == 0)
        truncated = self.current_step >= self.max_steps
        done_flag = terminated or truncated
        dones = np.array([done_flag] * self.num_agents)

        alive_target_ids = [t['id'] for t in self.targets if t['alive']]

        info = {
            "is_success": terminated,
            "killed_count": self.num_targets - self.alive_count,
            "alive_targets": alive_target_ids
        }

        return self._get_observations(), rewards, dones, truncated, info

    def _get_observations(self) -> np.ndarray:
        obs_batch = []
        for agent_i in self.agents:

            # [UPDATE] 获取当前区域的能耗倍率，作为状态输入
            cost_mult = self._get_cost_multiplier(agent_i['pos'])
            # 归一化: (cost - 1.0) / 2.0. 假设最大cost是3.0, 则范围[0, 1]
            cost_feat = (cost_mult - 1.0) / 2.0

            self_feats = [
                agent_i['pos'][0] / self.map_size,
                agent_i['pos'][1] / self.map_size,
                agent_i['speed'] / 30.0,
                agent_i['power'] / 20.0,
                agent_i['assigned_target'] / self.num_targets,
                cost_feat  # 将原来的 boolean 替换为 continuous severity
            ]

            id_feats = [0.0] * self.num_agents
            id_feats[agent_i['id']] = 1.0

            teammate_feats = []
            for agent_j in self.agents:
                if agent_i['id'] == agent_j['id']:
                    continue
                rel_pos = agent_j['pos'] - agent_i['pos']
                teammate_feats.extend([
                    rel_pos[0] / self.map_size,
                    rel_pos[1] / self.map_size,
                    agent_j['assigned_target'] / self.num_targets
                ])

            target_feats = []
            for target in self.targets:
                if target['alive']:
                    rel_pos = target['pos'] - agent_i['pos']
                    dist = np.linalg.norm(rel_pos)
                    is_in_range = 1.0 if dist <= self.attack_range else 0.0

                    target_feats.extend([
                        rel_pos[0] / self.map_size,
                        rel_pos[1] / self.map_size,
                        dist / self.map_size,
                        target['resistance'] / 40.0,
                        is_in_range,
                        1.0
                    ])
                else:
                    target_feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

            obs_batch.append(np.array(self_feats + id_feats + teammate_feats + target_feats, dtype=np.float32))
        return np.array(obs_batch)

    def close(self):
        if self.fig: plt.close(self.fig)

# END OF FILE: env/usv_env.py