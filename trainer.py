# FILE: trainer.py
# -*- coding: utf-8 -*-
"""
通用训练器类 - 科学评估版 (Scientific Eval)
[Update]:
1. 【核心】实现了固定评估种子 (Fixed Evaluation Seeds)。
   确保每次评估面对的都是完全相同的32个地图配置(怪的位置、USV出生点)，
   从而保证算法对比的公平性。
2. 保持详细的击杀分布输出。
3. 增加 Step Limit 警告。
"""
import os
import time
import logging
import numpy as np
import torch
import random
import swanlab
import platform
from typing import Dict, Any
from collections import Counter


def set_seed(seed: int):
    """固定全局随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(self, env, agent, config: Dict[str, Any]):
        self.env = env
        self.agent = agent
        self.cfg = config['training']

        # 1. 全局种子 (用于训练过程的随机性)
        self.seed = self.cfg.get('seed', 42)
        set_seed(self.seed)

        self.total_timesteps = self.cfg['total_timesteps']
        self.start_training_steps = self.cfg.get('start_training_steps', 10000)

        self.eval_interval = self.cfg.get('eval_interval', 20000)
        self.eval_episodes = self.cfg.get('eval_episodes', 32)

        # 2. [CRITICAL] 生成固定的评估种子列表
        # 无论何时调用 evaluate，都使用这组种子
        # 偏移量 10000 是为了避开训练初期的随机序列，保证测试集和训练集分布独立
        self.eval_seeds = [self.seed + 10000 + i for i in range(self.eval_episodes)]

        self.global_step = 0
        self.episode_num = 0

        self.model_dir = os.path.join("results", "models")
        os.makedirs(self.model_dir, exist_ok=True)

        self.is_windows = platform.system() == "Windows"
        if self.is_windows:
            logging.warning("Running on Windows. Ignoring potential 'grep' warnings.")

    def run(self):
        logging.info(f"🚀 Training Started! Max Steps: {self.total_timesteps} | Global Seed: {self.seed}")
        logging.info(f"🔒 Fixed Evaluation Seeds: {self.eval_seeds[0]} - {self.eval_seeds[-1]}")
        logging.info(f"🔥 Warmup Steps: {self.start_training_steps}")

        # 训练开始时，重置环境 (使用全局种子)
        obs, _ = self.env.reset(seed=self.seed)
        episode_reward = 0
        episode_step = 0
        recent_rewards = []
        recent_success = []

        while self.global_step < self.total_timesteps:
            # --- 1. Action Selection ---
            if self.global_step < self.start_training_steps:
                actions = np.random.randint(0, self.agent.action_dim, size=self.agent.num_agents)
            else:
                actions = self.agent.select_actions(obs, training=True)

            # --- 2. Environment Step ---
            next_obs, rewards, dones, truncated, info = self.env.step(actions)
            done_bool = np.any(dones) or truncated

            self.agent.replay_buffer.push(obs, actions, rewards, next_obs, dones)

            # --- 3. Learning ---
            train_metrics = {}
            if self.global_step >= self.start_training_steps:
                train_metrics = self.agent.learn()

            obs = next_obs
            episode_reward += np.mean(rewards)
            episode_step += 1
            self.global_step += 1

            # --- 4. Episode End ---
            if done_bool:
                self.episode_num += 1
                recent_rewards.append(episode_reward)
                if len(recent_rewards) > 100: recent_rewards.pop(0)

                is_success = float(info.get('is_success', False))
                recent_success.append(is_success)
                if len(recent_success) > 100: recent_success.pop(0)

                phase_name = "WARMUP" if self.global_step < self.start_training_steps else "TRAIN"

                logs = {
                    "Reward/Episode_Reward": episode_reward,
                    "Reward/Smoothed_Reward": np.mean(recent_rewards),
                    "Training/Epsilon": getattr(self.agent, 'epsilon', 0.0),
                    "Training/Success_Rate": np.mean(recent_success),
                    "Training/Episode_Length": episode_step
                }
                if phase_name == "TRAIN" and train_metrics:
                    logs.update({
                        "Debug/Loss": train_metrics.get('loss', 0),
                        "Debug/Mean_Q": train_metrics.get('mean_q', 0)
                    })
                swanlab.log(logs, step=self.global_step)

                if self.episode_num % 10 == 0:
                    logging.info(f"[{phase_name}] Ep {self.episode_num:05d} | Step {self.global_step} | "
                                 f"Rew: {episode_reward:.2f} | "
                                 f"Succ: {np.mean(recent_success) * 100:.1f}%")

                # 训练模式下，reset 不需要传特定种子，让它自然随机下去
                # Gymnasium 的 RandomNumberGenerator 会自动维护状态
                obs, _ = self.env.reset()
                episode_reward = 0
                episode_step = 0

            # --- 5. Evaluation ---
            if self.global_step % self.eval_interval == 0:
                self.evaluate()
                if self.global_step > self.start_training_steps:
                    if self.global_step % self.cfg.get('save_interval', 200000) == 0:
                        self.agent.save_model(os.path.join(self.model_dir, f"step_{self.global_step}.pt"))

        logging.info("Training Finished.")
        self.agent.save_model(os.path.join(self.model_dir, "final.pt"))
        swanlab.finish()

    def evaluate(self):
        """
        评估函数：使用固定的种子集合进行测试
        """
        eval_stats = {
            "rewards": [],
            "steps": [],
            "killed": [],
            "success": [],
            "timeout": []
        }

        # [CRITICAL] 遍历预设的固定种子列表
        for seed_idx, seed in enumerate(self.eval_seeds):
            # 使用指定种子重置环境，保证场景完全可复现
            obs, _ = self.env.reset(seed=seed)

            done = False
            ep_reward = 0
            steps = 0

            while not done:
                # 评估模式：确定性策略 (或极低噪声)
                actions = self.agent.select_actions(obs, training=False)
                next_obs, rewards, dones, truncated, info = self.env.step(actions)
                ep_reward += np.mean(rewards)
                obs = next_obs
                steps += 1

                if np.any(dones) or truncated:
                    done = True
                    eval_stats["rewards"].append(ep_reward)
                    eval_stats["steps"].append(steps)
                    eval_stats["killed"].append(info.get('killed_count', 0))
                    eval_stats["success"].append(1 if info.get('is_success') else 0)
                    # 只有当truncated为真且没有成功时，才算超时失败
                    is_timeout = 1 if (truncated and not info.get('is_success')) else 0
                    eval_stats["timeout"].append(is_timeout)

        # --- Metrics Calculation ---
        avg_reward = np.mean(eval_stats["rewards"])
        win_rate = np.mean(eval_stats["success"])
        avg_killed = np.mean(eval_stats["killed"])
        avg_steps = np.mean(eval_stats["steps"])
        timeout_rate = np.mean(eval_stats["timeout"])

        # --- Kill Distribution ---
        num_targets = self.env.num_targets
        kill_counts = Counter(eval_stats["killed"])
        total_eps = len(self.eval_seeds)

        print("\n" + "=" * 50)
        logging.info(f"⭐⭐ EVALUATION REPORT @ Step {self.global_step} ⭐⭐")
        print(f"  > Win Rate   : {win_rate * 100:.2f}%")
        print(f"  > Avg Reward : {avg_reward:.2f}")
        print(f"  > Avg Killed : {avg_killed:.2f} / {num_targets}")
        print(f"  > Avg Steps  : {avg_steps:.1f}")
        print(f"  > Timeout    : {timeout_rate * 100:.1f}%")
        print("-" * 30)
        print("  [Kill Distribution]")
        for k in range(num_targets + 1):
            count = kill_counts.get(k, 0)
            percent = (count / total_eps) * 100
            marker = " <--" if k == num_targets else ""
            print(f"  - Kill {k}: {count:02d} ({percent:5.1f}%){marker}")
        print("=" * 50 + "\n")

        # SwanLab Logging
        log_dict = {
            "Eval/Avg_Reward": avg_reward,
            "Eval/Win_Rate": win_rate,
            "Eval/Avg_Killed": avg_killed,
            "Eval/Avg_Steps": avg_steps,
            "Eval/Timeout_Rate": timeout_rate
        }
        for k in range(num_targets + 1):
            count = kill_counts.get(k, 0)
            log_dict[f"Eval_Dist/Kill_{k}_Percent"] = count / total_eps

        swanlab.log(log_dict, step=self.global_step)

# END OF FILE: trainer.py