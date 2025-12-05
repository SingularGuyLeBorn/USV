# FILE: trainer.py
# -*- coding: utf-8 -*-
"""
通用训练器类 - Epsilon 显式监控版
[Visual Upgrade]:
1. 训练日志明确打印 TrainEps (保留4位小数)。
2. 评估头部明确打印 "Train Eps vs Eval Eps" 对比，消除疑惑。
3. 保持模型活性监测 (W_Norm)。
"""
import os
import logging
import numpy as np
import torch
import random
import swanlab
import platform
import sys
from typing import Dict, Any, List
from collections import Counter

# 配置 Logging 输出到控制台
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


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

        # 1. Initialization
        self.seed = self.cfg.get('seed', 42)
        set_seed(self.seed)

        self.total_timesteps = self.cfg['total_timesteps']
        self.start_training_steps = self.cfg.get('start_training_steps', 5000)

        self.eval_interval = self.cfg.get('eval_interval', 20000)
        self.eval_episodes = self.cfg.get('eval_episodes', 32)
        # 固定评估种子
        self.eval_seeds = [self.seed + 10000 + i for i in range(self.eval_episodes)]

        self.model_dir = os.path.join("results", "models")
        os.makedirs(self.model_dir, exist_ok=True)

        self.global_step = 0
        self.episode_num = 0

    def _get_model_stats(self):
        """计算模型权重的L2范数，证明参数在变化"""
        total_norm = 0.0
        for p in self.agent.params:
            param_norm = p.data.norm(2)
            total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def _print_kill_histogram(self, kill_counts: Counter, num_targets: int, total_eps: int):
        """在控制台打印漂亮的字符直方图"""
        print(f"  [Kill Distribution Analysis] (N={total_eps})")
        for k in range(num_targets + 1):
            count = kill_counts.get(k, 0)
            percent = (count / total_eps) * 100

            # 制作进度条
            bar_len = int(percent / 4)  # 25个字符 = 100%
            bar = "█" * bar_len + "░" * (25 - bar_len)

            # 高亮全歼
            marker = "🏆" if k == num_targets and count > 0 else "  "
            if k == num_targets:
                label = f"ALL({k})"
            elif k == 0:
                label = "ZERO  "
            else:
                label = f"Kill {k}"

            print(f"  {marker} {label} : {bar} {count:03d} ({percent:5.1f}%)")

    def run(self):
        logging.info("=" * 60)
        logging.info(f"🚀 MISSION START | Seed: {self.seed} | Algo: {self.cfg.get('agent_name', 'QMIX')}")
        logging.info(f"🎯 Total Steps: {self.total_timesteps:,} | Warmup: {self.start_training_steps:,}")
        logging.info(f"🧪 Eval Episodes: {self.eval_episodes} (Fixed Seeds)")
        logging.info("=" * 60)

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

            # --- 2. Step ---
            next_obs, rewards, dones, truncated, info = self.env.step(actions)
            done_bool = np.any(dones) or truncated

            # --- 3. Buffer ---
            self.agent.replay_buffer.push(obs, actions, rewards, next_obs, dones)

            # --- 4. Learn ---
            train_metrics = {}
            if self.global_step >= self.start_training_steps:
                train_metrics = self.agent.learn()

            obs = next_obs
            episode_reward += np.mean(rewards)
            episode_step += 1
            self.global_step += 1

            # --- 5. Log ---
            if done_bool:
                self.episode_num += 1
                recent_rewards.append(episode_reward)
                if len(recent_rewards) > 100: recent_rewards.pop(0)

                is_success = float(info.get('is_success', False))
                recent_success.append(is_success)
                if len(recent_success) > 100: recent_success.pop(0)

                # 获取当前 Epsilon
                current_epsilon = getattr(self.agent, 'epsilon', 0.0)

                # SwanLab
                logs = {
                    "Reward/Episode_Reward": episode_reward,
                    "Reward/Smoothed_Reward": np.mean(recent_rewards),
                    "Training/Epsilon": current_epsilon,  # 记录
                    "Training/Success_Rate": np.mean(recent_success),
                    "Training/Episode_Length": episode_step,
                    "Debug/Model_Weight_Norm": self._get_model_stats()
                }
                if train_metrics:
                    logs.update({
                        "Debug/Loss": train_metrics.get('loss', 0),
                        "Debug/Mean_Q": train_metrics.get('mean_q', 0)
                    })
                swanlab.log(logs, step=self.global_step)

                # Console Print (Simplified for frequent updates)
                if self.episode_num % 20 == 0:
                    phase = "WARMUP" if self.global_step < self.start_training_steps else "TRAIN"
                    weight_norm = self._get_model_stats()

                    logging.info(
                        f"[{phase:^6}] Ep {self.episode_num:05d} | Step {self.global_step / 1000:6.1f}k | "
                        f"TrainEps: {current_epsilon:.4f} | "  # <--- 显式打印 TrainEps
                        f"W_Norm: {weight_norm:.2f} | "
                        f"Rew: {np.mean(recent_rewards):6.2f} | "
                        f"Succ: {np.mean(recent_success) * 100:4.1f}%"
                    )

                obs, _ = self.env.reset()
                episode_reward = 0
                episode_step = 0

            # --- 6. Evaluate ---
            if self.global_step % self.eval_interval == 0:
                self.evaluate()
                if self.global_step > self.start_training_steps:
                    self.agent.save_model(os.path.join(self.model_dir, f"step_{self.global_step}.pt"))

        logging.info("🏁 Training Finished.")
        self.agent.save_model(os.path.join(self.model_dir, "final.pt"))
        swanlab.finish()

    def evaluate(self):
        """
        旗舰级详细评估报告
        """
        current_train_eps = getattr(self.agent, 'epsilon', 0.0)

        print("\n" + "=" * 80)
        # 明确展示: 训练到了哪个 Epsilon, 本次评估用的是哪个 Epsilon
        logging.info(f"🔎 EVALUATION @ Step {self.global_step}")
        logging.info(f"   ► Current Training Epsilon : {current_train_eps:.4f}")
        logging.info(f"   ► Evaluation Mode          : GREEDY (Eps=0.0000)")
        print("-" * 80)

        eval_stats = {
            "rewards": [],
            "success": [],
            "killed": [],
            "timeout": [],
            "steps": []
        }

        for i, seed in enumerate(self.eval_seeds):
            obs, _ = self.env.reset(seed=seed)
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
                    is_win = 1 if info.get('is_success') else 0

                    eval_stats["rewards"].append(ep_reward)
                    eval_stats["success"].append(is_win)
                    eval_stats["killed"].append(info.get('killed_count', 0))
                    eval_stats["steps"].append(steps)
                    eval_stats["timeout"].append(1 if truncated and not is_win else 0)

        # 统计分析
        n_eps = len(self.eval_seeds)
        win_rate = np.mean(eval_stats["success"])
        avg_rew = np.mean(eval_stats["rewards"])
        std_rew = np.std(eval_stats["rewards"])
        avg_killed = np.mean(eval_stats["killed"])
        avg_steps = np.mean(eval_stats["steps"])
        timeout_rate = np.mean(eval_stats["timeout"])

        kill_counts = Counter(eval_stats["killed"])

        current_weight_norm = self._get_model_stats()

        # --- 打印报表 ---
        print(f"  📊 Summary (N={n_eps}):")
        print(f"     ► Model W_Norm   : {current_weight_norm:.4f}")
        print(f"     ► Win Rate       : {win_rate * 100:6.2f}%  {'🔥' if win_rate > 0.8 else ''}")
        print(f"     ► Avg Reward     : {avg_rew:6.2f} (±{std_rew:.2f})")
        print(f"     ► Avg Killed     : {avg_killed:6.2f} / {self.env.num_targets}")
        print(f"     ► Avg Steps      : {avg_steps:6.1f}")
        print(f"     ► Timeout Rate   : {timeout_rate * 100:6.2f}%")
        print("-" * 40)

        # 打印直方图
        self._print_kill_histogram(kill_counts, self.env.num_targets, n_eps)

        print("=" * 80 + "\n")

        # 上传 SwanLab
        swanlab.log({
            "Eval/Win_Rate": win_rate,
            "Eval/Avg_Reward": avg_rew,
            "Eval/Timeout_Rate": timeout_rate,
            "Eval/Avg_Killed": avg_killed
        }, step=self.global_step)

# END OF FILE: trainer.py