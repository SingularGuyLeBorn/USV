# FILE: utils/feasibility_filter.py
# -*- coding: utf-8 -*-
import numpy as np
import logging
import math
from typing import Dict, Any


class FeasibilityFilter:
    """
    算法可行性过滤器
    在正式训练前，对环境配置、物理约束和探索难度进行“体检”。
    """

    def __init__(self, env, config: Dict[str, Any]):
        self.env = env
        self.config = config
        self.params = config['env_params']

        # 获取关键参数
        self.map_size = self.params['map_size']
        self.max_steps = self.params['max_steps']
        self.min_speed = self.params['agent_speed_range'][0]
        self.num_targets = self.params['num_targets']
        self.num_agents = self.params['num_agents']

        self.logger = logging.getLogger("FeasibilityFilter")

    def check(self) -> bool:
        """
        执行所有检查。
        Returns:
            bool: True 表示通过或仅有警告，False 表示存在致命缺陷。
        """
        self.logger.info("🔎 Starting Feasibility Check...")

        passed_physics = self._check_physics()
        passed_exploration = self._check_exploration_difficulty()
        passed_capacity = self._check_model_capacity()

        if passed_physics and passed_exploration and passed_capacity:
            self.logger.info("✅ Feasibility Check PASSED. The task is theoretically solvable.")
            return True
        else:
            self.logger.warning("⚠️ Feasibility Check FAILED or WARNING. Training may fail.")
            # 我们只返回 False 如果物理上不可行，其他情况只报警不阻断
            return passed_physics

    def _check_physics(self) -> bool:
        """
        检查1: 物理可行性
        判断时间限制内是否足够跑完地图。
        """
        # 计算地图对角线距离
        diagonal_dist = math.sqrt(2 * (self.map_size ** 2))

        # 智能体最大理论航程 (考虑最小速度，保守估计)
        max_range = self.min_speed * self.max_steps

        # 我们假设要完成任务，至少需要跑 1.5 倍的对角线距离 (考虑绕路和多目标)
        required_range = diagonal_dist * 1.5

        self.logger.info(f"   [Physics] Map Diagonal: {diagonal_dist:.1f}, Max Range: {max_range:.1f}")

        if max_range < diagonal_dist:
            self.logger.error("❌ FATAL: Max steps too short! Agents cannot even cross the map once.")
            return False
        elif max_range < required_range:
            self.logger.warning("⚠️ WARNING: Time is tight. Agents must take near-optimal paths.")
            return True
        else:
            self.logger.info("   [Physics] Time budget is sufficient.")
            return True

    def _check_exploration_difficulty(self, sample_episodes: int = 50) -> bool:
        """
        检查2: 探索难度 (蒙特卡洛采样)
        运行 N 局纯随机策略，看是否能拿到任何正向奖励。
        """
        total_kills = 0
        hit_reward_count = 0

        self.logger.info(f"   [Exploration] Sampling {sample_episodes} random episodes...")

        for _ in range(sample_episodes):
            _, _ = self.env.reset()
            done = False
            while not done:
                # 纯随机动作
                actions = np.random.randint(0, self.env.action_space.n, size=self.num_agents)
                _, rewards, dones, truncated, info = self.env.step(actions)

                if np.max(rewards) > 0:  # 只要有人拿到正奖励
                    hit_reward_count += 1

                if np.any(dones) or truncated:
                    done = True
                    total_kills += info.get('killed_count', 0)

        avg_kill = total_kills / sample_episodes

        self.logger.info(f"   [Exploration] Avg Random Kills: {avg_kill:.2f} / {self.num_targets}")

        if total_kills == 0 and hit_reward_count == 0:
            self.logger.warning("⚠️ WARNING: Zero rewards in random exploration. "
                                "Task might be too sparse for epsilon-greedy (Need RND/Curiosity).")
            # 这不是物理致命错误，所以返回 True 但带有警告
            return True
        else:
            self.logger.info("   [Exploration] Random agents can find rewards. Task is learnable.")
            return True

    def _check_model_capacity(self) -> bool:
        """
        检查3: 模型容量
        """
        # 获取观测维度
        obs_dim = self.env.observation_space.shape[0]

        # 获取模型隐藏层大小 (假设 QMIX/MADDPG 结构类似)
        if 'agent_network' in self.config['model']:
            hidden_dim = self.config['model']['agent_network']['hidden_dim']
        elif 'actor' in self.config['model']:
            hidden_dim = self.config['model']['actor']['hidden_dims'][0]
        else:
            hidden_dim = 64  # Default fallback

        self.logger.info(f"   [Model] Input Dim: {obs_dim}, Hidden Dim: {hidden_dim}")

        if hidden_dim < obs_dim:
            self.logger.warning(f"⚠️ WARNING: Hidden dimension ({hidden_dim}) is smaller than Input ({obs_dim}). "
                                "Information bottleneck risk.")
            return True
        else:
            self.logger.info("   [Model] Model capacity seems adequate.")
            return True

# END OF FILE: utils/feasibility_filter.py