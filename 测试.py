"""
PPO 模型评估 - 单函数实现
调用游戏.py + 加载训练模型 + 可视化评估
"""
import sys
import os
import numpy as np
import pygame
from stable_baselines3 import PPO

# 导入游戏模块
from 游戏 import CartPoleGame


def evaluate():
    """
    模型评估全流程（单函数完成：环境创建+模型加载+可视化评估）
    """
    
    # ===== Gym环境适配器类 =====
    class CartPoleGymEnv:
        def __init__(self, render_mode='human', max_steps=500):
            self.max_steps = max_steps
            self.game = CartPoleGame()
            self.game.set_max_steps(max_steps)
            self.render_mode = render_mode
            if render_mode == 'human':
                self.game.enable_render()
        
        def reset(self, seed=None, options=None):
            state = self.game.reset_game(seed=seed)
            obs = state.copy()
            obs[0] /= 4.8
            obs[1] = np.clip(obs[1] / 10.0, -1.0, 1.0)
            obs[2] /= 2.5
            obs[3] = np.clip(obs[3] / 10.0, -1.0, 1.0)
            return obs.astype(np.float32)
        
        def step(self, action):
            state, reward, done, truncated = self.game.step_game(action)
            obs = state.copy()
            obs[0] /= 4.8
            obs[1] = np.clip(obs[1] / 10.0, -1.0, 1.0)
            obs[2] /= 2.5
            obs[3] = np.clip(obs[3] / 10.0, -1.0, 1.0)
            if self.render_mode == 'human':
                self.game.render_game()
            return obs.astype(np.float32), reward, done, truncated
        
        def close(self):
            self.game.close_game()
    
    # ===== 配置参数 =====
    MODEL_PATH = "models/ppo_cartpole-500000.zip"
    N_EPISODES = 5
    
    print("="*60)
    print("PPO 模型评估")
    print("="*60)
    
    # ===== 第1步：加载模型 =====
    if not os.path.exists(MODEL_PATH):
        print(f"错误：模型文件不存在 - {MODEL_PATH}")
        print("请先运行训练.py进行训练")
        return
    
    model = PPO.load(MODEL_PATH, device="cpu")

    # ===== 第2步：创建环境 =====
    env = CartPoleGymEnv(render_mode='human', max_steps=500)
    print(f"模型环境已创建已加载: {MODEL_PATH}")
    
    # ===== 第3步：评估循环 =====
    for episode in range(1, N_EPISODES + 1):
        obs = env.reset(seed=None)
        total_reward = 0.0
        step_count = 0
        done = False
        truncated = False
        action_history = []  # 记录动作历史
        
        print(f"\n--- 第 {episode}/{N_EPISODES} 回合 ---")
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            action_history.append(action)  # 记录动作
            obs, reward, done, truncated = env.step(action)
            total_reward += reward
            step_count += 1
            
            # 处理Pygame事件（防止窗口无响应）
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    print("\n评估已中断")
                    return
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                        env.close()
                        print("\n评估已中断")
                        return
        
        print(f"步数: {step_count}, 总奖励: {total_reward:.1f}")
        print(f"动作序列: {action_history}")  # 打印动作序列
    
    # ===== 第4步：清理资源 =====
    env.close()
    print("\n" + "="*60)
    print("评估完成")
    print("="*60)


if __name__ == '__main__':
    evaluate()
