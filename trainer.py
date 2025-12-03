# FILE: trainer.py
# -*- coding: utf-8 -*-
"""
通用训练器类 - 深度诊断版
[Update]:
1. 大幅增强 Evaluate 日志，输出每局详细数据。
2. 统计 Min/Max/Mean Steps，帮助判断是否在拖延时间。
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


def set_seed(seed: int):
    """固定所有随机种子，确保实验可复现"""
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

        # 1. 设置随机种子
        self.seed = self.cfg.get('seed', 42)
        set_seed(self.seed)

        # 2. 读取训练参数
        self.total_timesteps = self.cfg['total_timesteps']
        self.start_training_steps = self.cfg.get('start_training_steps', 10000)

        self.eval_interval = self.cfg.get('eval_interval', 2000)
        self.eval_episodes = self.cfg.get('eval_episodes', 5)

        self.global_step = 0
        self.episode_num = 0

        self.model_dir = os.path.join("results", "models")
        os.makedirs(self.model_dir, exist_ok=True)

        # Windows 兼容性检查
        self.is_windows = platform.system() == "Windows"
        if self.is_windows:
            logging.warning("Running on Windows. Ignoring potential 'grep' warnings.")

    def run(self):
        logging.info(f"🚀 Training Started! Max Steps: {self.total_timesteps} | Seed: {self.seed}")
        logging.info(f"🔥 Warmup Steps: {self.start_training_steps}")

        obs, _ = self.env.reset(seed=self.seed)
        episode_reward = 0
        episode_step = 0
        recent_rewards = []
        recent_success = []

        while self.global_step < self.total_timesteps:
            # --- 1. 动作选择 ---
            if self.global_step < self.start_training_steps:
                actions = np.random.randint(0, self.agent.action_dim, size=self.agent.num_agents)
            else:
                actions = self.agent.select_actions(obs, training=True)

            # --- 2. 环境交互 ---
            next_obs, rewards, dones, truncated, info = self.env.step(actions)

            done_bool = np.any(dones) or truncated

            # 推入经验池
            self.agent.replay_buffer.push(obs, actions, rewards, next_obs, dones)

            # --- 3. 模型训练 ---
            train_metrics = {}
            if self.global_step >= self.start_training_steps:
                train_metrics = self.agent.learn()

            obs = next_obs
            episode_reward += np.mean(rewards)
            episode_step += 1
            self.global_step += 1

            # --- 4. Episode 结束处理 ---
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

                # 只在每10局打印一次，避免刷屏
                if self.episode_num % 10 == 0:
                    logging.info(f"[{phase_name}] Ep {self.episode_num:04d} | Step {self.global_step} | "
                                 f"Rew: {episode_reward:.2f} | "
                                 f"Succ: {np.mean(recent_success) * 100:.1f}%")

                obs, _ = self.env.reset()
                episode_reward = 0
                episode_step = 0

            # --- 5. 定期评估 ---
            if self.global_step % self.eval_interval == 0:
                self.evaluate()
                if self.global_step > self.start_training_steps:
                    if self.global_step % self.cfg.get('save_interval', 50000) == 0:
                        self.agent.save_model(os.path.join(self.model_dir, f"step_{self.global_step}.pt"))

        logging.info("Training Finished.")
        self.agent.save_model(os.path.join(self.model_dir, "final.pt"))
        swanlab.finish()

    def evaluate(self):
        """
        评估函数：使用贪婪策略，详细统计失败原因
        """
        eval_stats = {
            "rewards": [],
            "steps": [],
            "killed": [],
            "success": [],
            "timeout": []
        }

        for i in range(self.eval_episodes):
            obs, _ = self.env.reset()
            done = False
            ep_reward = 0
            steps = 0

            while not done:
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
                    eval_stats["timeout"].append(1 if truncated and not info.get('is_success') else 0)

        # 统计分析
        avg_reward = np.mean(eval_stats["rewards"])
        win_rate = np.mean(eval_stats["success"])
        avg_killed = np.mean(eval_stats["killed"])
        avg_steps = np.mean(eval_stats["steps"])
        timeout_rate = np.mean(eval_stats["timeout"])

        min_steps = np.min(eval_stats["steps"])
        max_steps = np.max(eval_stats["steps"])

        logging.info(f"⭐⭐ Evaluation @ Step {self.global_step} ⭐⭐")
        logging.info(f"    Avg Reward : {avg_reward:.2f}")
        logging.info(f"    Win Rate   : {win_rate * 100:.1f}%")
        logging.info(f"    Avg Killed : {avg_killed:.1f}")
        logging.info(f"    Avg Steps  : {avg_steps:.1f} (Min: {min_steps}, Max: {max_steps})")
        logging.info(f"    Timeout Rate: {timeout_rate * 100:.1f}%")

        # 打印详细的最后3局情况，看看死因
        logging.info(f"    Last 3 Eps Details: Steps={eval_stats['steps'][-3:]}, Killed={eval_stats['killed'][-3:]}")

        swanlab.log({
            "Eval/Avg_Reward": avg_reward,
            "Eval/Win_Rate": win_rate,
            "Eval/Avg_Killed": avg_killed,
            "Eval/Avg_Steps": avg_steps,
            "Eval/Timeout_Rate": timeout_rate
        }, step=self.global_step)