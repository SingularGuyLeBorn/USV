# FILE: main.py
# -*- coding: utf-8 -*-
"""
主程序入口 - 最终稳定版
- 集成了 FeasibilityFilter，在训练前进行自动诊断。
"""
import argparse
import logging
import yaml
import os
import sys
import swanlab
from typing import Dict, Any

from env.usv_env import USVTaskAllocationEnv
from trainer import Trainer
from utils.feasibility_filter import FeasibilityFilter  # [NEW]

# 引入所有算法 Agent
from agents.iql import IQL_Agent
from agents.qmix import QMIX_Agent
from agents.maddpg import MADDPG_Agent
from agents.hasac import HA_SAC_Agent

# 配置日志记录器
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main(args: argparse.Namespace) -> None:
    logging.info("Initializing MARL platform for USV Task Allocation.")

    # 1. 加载一体化配置
    full_config = load_config(args.config)

    # 提取算法和环境配置
    algo_config = {
        'agent_name': full_config['agent_name'],
        'training': full_config['training'],
        'params': full_config['params'],
        'model': full_config['model']
    }
    env_config = {
        'env_name': full_config['env_name'],
        'params': full_config['env_params'],
        'reward': full_config['reward']
    }

    # 2. 初始化 SwanLab
    swanlab.init(
        project="USV-Task-Allocation-Stable",
        experiment_name=f"{algo_config['agent_name']}_FeasibilityCheck",
        config=full_config,
        mode="cloud"
    )

    # 3. 初始化环境
    env = USVTaskAllocationEnv(env_config)
    logging.info(f"Environment initialized: {env_config['env_name']}")

    # --- [NEW] Feasibility Check (核心过滤模块) ---
    logging.info(">>> Running Pre-flight Checks...")
    feasibility_checker = FeasibilityFilter(env, full_config)
    is_feasible = feasibility_checker.check()

    if not is_feasible:
        logging.error("⛔ ABORTING: The task is physically impossible with current settings!")
        logging.error("Please increase 'max_steps' or 'agent_speed', or reduce 'map_size'.")
        sys.exit(1)  # 强制退出，节省时间

    logging.info(">>> Checks passed. Proceeding to agent initialization.")
    # --------------------------------------------

    # 4. 初始化智能体
    algo_config['params']['obs_dim'] = env.observation_space.shape[0]
    algo_config['params']['action_dim'] = env.action_space.n
    algo_config['params']['num_agents'] = env_config['params']['num_agents']

    if 'num_targets' in env_config['params']:
        algo_config['params']['num_targets'] = env_config['params']['num_targets']

    agent_name = algo_config['agent_name']
    agent = None
    logging.info(f"Initializing Algorithm: {agent_name} ...")

    if agent_name == "IQL":
        agent = IQL_Agent(algo_config['params'], algo_config['model'])
    elif agent_name == "QMIX":
        agent = QMIX_Agent(algo_config['params'], algo_config['model'])
    elif agent_name == "MADDPG":
        agent = MADDPG_Agent(algo_config['params'], algo_config['model'])
    elif agent_name == "HA_SAC":
        agent = HA_SAC_Agent(algo_config['params'], algo_config['model'])
    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    logging.info(f"{agent_name} Agent initialized successfully.")

    # 5. 初始化训练器并开始训练
    trainer = Trainer(env, agent, full_config)
    trainer.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/env_config.yaml',
                        help="Path to the all-in-one YAML configuration file.")
    cli_args = parser.parse_args()
    main(cli_args)