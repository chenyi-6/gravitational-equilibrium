"""
PPO 训练全流程 - 双函数实现
函数1: create_env() - Gym环境包装（调用游戏.py）
函数2: train() - 训练流程（向量化环境+PPO训练+保存）
"""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# 导入游戏模块
from 游戏 import CartPoleGame


def create_env(max_steps=500):  # 创建Gym环境函数
    """
    创建CartPole Gym环境（单函数覆盖Gym适配，调用游戏.py的CartPoleGame）
    
    参数:
        render_mode: 渲染模式 (None/'human'/'rgb_array')
        max_steps: 最大步数
    
    返回:
        CartPoleGymEnv实例
    """
    
    # ===== Gym环境适配器类 =====
    class CartPoleGymEnv(gym.Env):  # 继承gym.Env的环境适配器类
        metadata = {'render_fps': 50}  # 元数据：帧率
        
        def __init__(self,max_steps=500):  # 初始化方法
            super().__init__()  # 调用父类初始化
            self.max_steps = max_steps  # 保存最大步数
            self.game = CartPoleGame()  # 创建游戏实例（调用游戏.py）
            self.game.set_max_steps(max_steps)  # 设置游戏最大步数
            high = np.array([4.8, np.finfo(np.float32).max, 2.5, np.finfo(np.float32).max], dtype=np.float32)  # 定义观测空间上界
            self.observation_space = spaces.Box(-high, high, dtype=np.float32)  # 创建连续观测空间
            self.action_space = spaces.Discrete(3)  # 创建离散动作空间（3个动作）
        
        def reset(self, seed=None, options=None):  # 重置环境方法
            super().reset(seed=seed)  # 调用父类重置
            state = self.game.reset_game(seed=seed)  # 重置游戏状态
            obs = state.copy()  # 复制状态作为观测
            obs[0] /= 4.8  # 归一化小车位置
            obs[1] = np.clip(obs[1] / 10.0, -1.0, 1.0)  # 归一化并裁剪小车速度
            obs[2] /= 2.5  # 归一化杆子角度
            obs[3] = np.clip(obs[3] / 10.0, -1.0, 1.0)  # 归一化并裁剪杆子角速度
            return obs.astype(np.float32), {}  # 返回float32观测和空信息字典

# """
# │ 1. SB3调用 env.step(action)                 │
# │         ↓                                   │
# │ 2. 环境执行 self.game.step_game(action)     │
# │         ↓                                   │
# │ 3. 游戏更新物理状态 + 计算奖励               │
# │         ↓                                   │
# │ 4. 环境归一化状态 → obs                     │
# │         ↓                                   │
# │ 5. 返回 (obs, reward, done, truncated, {})  │
# │         ↓                                   │
# │ 6. SB3用新obs训练模型                        │
# │         ↓                                   │
# │ 7. 模型生成下一个action                      │
# │         └────→ 回到步骤1
# """
        def step(self, action):  # 执行一步环境交互
            state, reward, done, truncated = self.game.step_game(action)  # 执行游戏步进
            obs = state.copy()  # 复制状态作为观测
            obs[0] /= 4.8  # 归一化小车位置
            obs[1] = np.clip(obs[1] / 10.0, -1.0, 1.0)  # 归一化并裁剪小车速度
            obs[2] /= 2.5  # 归一化杆子角度
            obs[3] = np.clip(obs[3] / 10.0, -1.0, 1.0)  # 归一化并裁剪杆子角速度

            return obs.astype(np.float32), reward, done, truncated, {}  # 返回观测、奖励、终止标志、截断标志、空信息

        def close(self):  # 关闭环境方法
            self.game.close_game()  # 关闭游戏
    
    # ===== 返回环境实例 =====
    return CartPoleGymEnv(max_steps=max_steps)  # 返回环境实例


def train():  # 训练函数
    """
    PPO训练全流程（单函数完成：向量化环境+模型创建+训练+保存）
    """
    
    # ===== 配置参数 =====
    MODEL_PATH = "models/ppo_cartpole-1000000.zip"  # 模型保存路径
    N_ENVS = 10  # 并行环境数量
    N_STEPS = 2048  # 每次更新的采样步数
    BATCH_SIZE = 64  # 小批量大小
    TOTAL_TIMESTEPS = 1000000  # 总训练步数
    LEARNING_RATE = 3e-4  # 学习率
    GAMMA = 0.99  # 折扣因子
    
    print("="*60)  # 打印分隔线
    print("PPO 训练全流程 - 双函数实现")  # 打印标题
    print("="*60)  # 打印分隔线
    
    # ===== 第1步：创建向量化环境 =====
    vec_env = make_vec_env(  # 创建向量环境
        create_env,  # 环境创建函数
        n_envs=N_ENVS,  # 并行环境数量
        env_kwargs={"max_steps": 500}  # 传递给环境构造函数的参数
    )
    
    # ===== 第2步：创建PPO模型 =====
    model = PPO(  # 创建PPO算法实例
        policy="MlpPolicy",  # 策略网络类型：多层感知机
        env=vec_env,  # 向量化训练环境
        learning_rate=LEARNING_RATE,  # 学习率
        n_steps=N_STEPS,  # 每次更新的采样步数
        batch_size=BATCH_SIZE,  # 小批量大小
        gamma=GAMMA,  # 折扣因子
        device="cpu",  # 使用CPU训练
        verbose=1  # 显示训练日志
    )
    
    # ===== 第3步：开始训练 =====
    model.learn(total_timesteps=TOTAL_TIMESTEPS)  # 执行训练循环
    
    # ===== 第4步：保存模型 =====
    os.makedirs("models", exist_ok=True)  # 创建模型目录（如不存在）
    model.save(MODEL_PATH)  # 保存模型到zip文件
    print(f"\n模型已保存至: {MODEL_PATH}")  # 打印保存路径
    
    # ===== 第5步：清理资源 =====
    vec_env.close()  # 关闭向量化环境


if __name__ == '__main__':
    train()
