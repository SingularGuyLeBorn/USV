# FILE: trainer.py
# -*- coding: utf-8 -*-
"""
通用训练器类 - 支持 Episode 级缓冲与 Balanced Sampling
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

        self.seed = self.cfg.get('seed', 42)
        set_seed(self.seed)

        self.total_timesteps = self.cfg['total_timesteps']
        self.start_training_steps = self.cfg.get('start_training_steps', 5000)

        self.eval_interval = self.cfg.get('eval_interval', 20000)
        self.eval_episodes = self.cfg.get('eval_episodes', 20)
        self.eval_seeds = [self.seed + 10000 + i for i in range(self.eval_episodes)]

        self.model_dir = os.path.join("results", "models")
        os.makedirs(self.model_dir, exist_ok=True)

        self.global_step = 0
        self.episode_num = 0

    def _get_model_stats(self):
        total_norm = 0.0
        for p in self.agent.params:
            param_norm = p.data.norm(2)
            total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def _print_kill_histogram(self, kill_counts: Counter, num_targets: int, total_eps: int):
        print(f"  [Kill Distribution Analysis] (N={total_eps})")
        for k in range(num_targets + 1):
            count = kill_counts.get(k, 0)
            percent = (count / total_eps) * 100
            bar_len = int(percent / 4)
            bar = "█" * bar_len + "░" * (25 - bar_len)
            marker = "🏆" if k == num_targets and count > 0 else "  "
            print(f"  {marker} Kill {k} : {bar} {count:03d} ({percent:5.1f}%)")

    def run(self):
        logging.info("=" * 60)
        logging.info(f"🚀 MISSION START | Algo: {self.cfg.get('agent_name', 'QMIX')}")
        logging.info("=" * 60)

        obs, _ = self.env.reset(seed=self.seed)
        episode_reward = 0
        episode_step = 0

        recent_rewards = []
        recent_success = []
        last_grad_norm = 0.0

        # [NEW] Episode Buffer
        episode_buffer = []

        while self.global_step < self.total_timesteps:

            if self.global_step < self.start_training_steps:
                actions = np.random.randint(0, self.agent.action_dim, size=self.agent.num_agents)
            else:
                actions = self.agent.select_actions(obs, training=True)

            next_obs, rewards, dones, truncated, info = self.env.step(actions)
            done_bool = np.any(dones) or truncated

            # [NEW] 暂存这一步的数据
            episode_buffer.append((obs, actions, rewards, next_obs, dones))

            # Learn (Step-based update)
            train_metrics = {}
            if self.global_step >= self.start_training_steps:
                train_metrics = self.agent.learn()
                last_grad_norm = train_metrics.get('grad_norm', 0.0)

            obs = next_obs
            episode_reward += np.mean(rewards)
            episode_step += 1
            self.global_step += 1

            if done_bool:
                self.episode_num += 1
                is_success = float(info.get('is_success', False))

                # [NEW] Episode 结束，将暂存的数据根据胜负存入不同的 Buffer
                # 如果是 BalancedBuffer，它需要 is_success 标志
                # 如果是普通 Buffer，它忽略这个标志
                if hasattr(self.agent.replay_buffer, 'push_batch'):
                    # 针对支持批量插入的 Buffer
                    pass
                else:
                    # 逐条插入
                    for transition in episode_buffer:
                        # 兼容性处理：检查 push 方法的签名
                        # 如果是 BalancedBuffer，它接受 6 个参数
                        try:
                            self.agent.replay_buffer.push(*transition, is_success_episode=bool(is_success))
                        except TypeError:
                            # 旧的 Buffer 只有 5 个参数
                            self.agent.replay_buffer.push(*transition)

                episode_buffer = []  # 清空暂存区

                # Logging & Reset
                recent_rewards.append(episode_reward)
                if len(recent_rewards) > 100: recent_rewards.pop(0)
                recent_success.append(is_success)
                if len(recent_success) > 100: recent_success.pop(0)

                current_epsilon = getattr(self.agent, 'epsilon', 0.0)

                swanlab.log({
                    "Reward/Episode_Reward": episode_reward,
                    "Reward/Smoothed_Reward": np.mean(recent_rewards),
                    "Training/Epsilon": current_epsilon,
                    "Training/Success_Rate": np.mean(recent_success),
                    "Debug/Grad_Norm": last_grad_norm
                }, step=self.global_step)

                if self.episode_num % 20 == 0:
                    phase = "WARMUP" if self.global_step < self.start_training_steps else "TRAIN"
                    weight_norm = self._get_model_stats()
                    logging.info(
                        f"[{phase:^6}] Ep {self.episode_num:05d} | Step {self.global_step / 1000:6.1f}k | "
                        f"Eps: {current_epsilon:.4f} | W_Norm: {weight_norm:.2f} | "
                        f"Succ: {np.mean(recent_success) * 100:4.1f}%"
                    )

                obs, _ = self.env.reset()
                episode_reward = 0
                episode_step = 0

            if self.global_step % self.eval_interval == 0:
                self.evaluate()
                if self.global_step > self.start_training_steps:
                    self.agent.save_model(os.path.join(self.model_dir, f"step_{self.global_step}.pt"))

        logging.info("🏁 Training Finished.")
        self.agent.save_model(os.path.join(self.model_dir, "final.pt"))
        swanlab.finish()

    def evaluate(self):
        """Evaluate"""
        current_train_eps = getattr(self.agent, 'epsilon', 0.0)

        print("\n" + "=" * 80)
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

        n_eps = len(self.eval_seeds)
        win_rate = np.mean(eval_stats["success"])
        avg_rew = np.mean(eval_stats["rewards"])
        std_rew = np.std(eval_stats["rewards"])
        avg_killed = np.mean(eval_stats["killed"])
        avg_steps = np.mean(eval_stats["steps"])
        timeout_rate = np.mean(eval_stats["timeout"])

        kill_counts = Counter(eval_stats["killed"])
        current_weight_norm = self._get_model_stats()

        print(f"  📊 Summary (N={n_eps}):")
        print(f"     ► Model W_Norm   : {current_weight_norm:.4f}")
        print(f"     ► Win Rate       : {win_rate * 100:6.2f}%  {'🔥' if win_rate > 0.8 else ''}")
        print(f"     ► Avg Reward     : {avg_rew:6.2f} (±{std_rew:.2f})")
        print(f"     ► Avg Killed     : {avg_killed:6.2f} / {self.env.num_targets}")
        print(f"     ► Avg Steps      : {avg_steps:6.1f}")
        print(f"     ► Timeout Rate   : {timeout_rate * 100:6.2f}%")
        print("-" * 40)

        self._print_kill_histogram(kill_counts, self.env.num_targets, n_eps)

        print("=" * 80 + "\n")

        swanlab.log({
            "Eval/Win_Rate": win_rate,
            "Eval/Avg_Reward": avg_rew,
            "Eval/Timeout_Rate": timeout_rate,
            "Eval/Avg_Killed": avg_killed
        }, step=self.global_step)

# END OF FILE: trainer.py