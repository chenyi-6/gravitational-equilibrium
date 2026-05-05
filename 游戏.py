import pygame  # 导入Pygame库，用于图形渲染
import numpy as np
class CartPoleGame:  # 定义倒立摆游戏类，纯物理引擎不依赖Gym
    """纯物理引擎 + Pygame 渲染，不依赖 Gym"""

    def __init__(self):  # 初始化方法，设置物理参数和状态
        self.gravity = 12.0  # 重力加速度，12.0 m/s²
        self.masscart = 2.0  # 小车质量，2.0 kg
        self.masspole = 20.0  # 杆子质量，20.0 kg
        self.length = 1.5  # 杆子长度，1.5 m
        self.tau = 0.02  # 时间步长，0.02秒（50Hz）
        self.cart_speed = 5.0  # 小车移动速度，5.0 m/s
        self.theta_threshold = 30 * 2 * np.pi / 360  # 角度阈值，30度转换为弧度
        self.x_threshold = 2.4  # 位置阈值，±2.4 m
        self.state = None  # 当前状态数组 [x, x_dot, theta, theta_dot]
        self.step_count = 0  # 当前回合的步数计数器
        self.max_steps = 500  # 最大步数限制
        self.screen = None  # Pygame显示屏幕对象
        self.clock = None  # Pygame时钟对象
        self.render_enabled = False  # 渲染启用标志

    def set_max_steps(self, max_steps):  # 设置最大步数
        self.max_steps = max_steps

    def reset_game(self, seed=None):  # 重置游戏状态
        if seed is not None:
            np.random.seed(seed)
        low = np.array([-0.05, -0.05, -0.05, -0.05])
        high = np.array([0.05, 0.05, 0.05, 0.05])
        self.state = np.random.uniform(low=low, high=high)
        self.step_count = 0
        return self.state.copy()

    def step_game(self, action):  # 执行一步物理仿真
        x, x_dot_old, theta, theta_dot = self.state  # 解包当前状态
        if action == 2:  # 如果动作是向右
            x_dot = self.cart_speed  # 小车向右移动
        elif action == 0:  # 如果动作是向左
            x_dot = -self.cart_speed  # 小车向左移动
        else:  # 如果动作是停止(action=1)
            x_dot = 0.0  # 小车不动
        x = x + self.tau * x_dot  # 更新小车位置
        xacc = (x_dot - x_dot_old) / self.tau if self.tau > 0 else 0.0  # 计算小车加速度
        thetaacc = (self.gravity * np.sin(theta) - xacc * np.cos(theta)) / self.length  # 计算杆子角加速度
        theta_dot = theta_dot + self.tau * thetaacc  # 更新杆子角速度
        theta = theta + self.tau * theta_dot  # 更新杆子角度
        self.state = np.array([x, x_dot, theta, theta_dot])  # 更新状态数组
        self.step_count += 1  # 步数加1
        done = bool(
            x < -self.x_threshold or x > self.x_threshold or theta < -self.theta_threshold or theta > self.theta_threshold)  # 判断是否失败
        truncated = bool(self.step_count >= self.max_steps)  # 判断是否超时
        
        # 奖励设计：鼓励使用动作1(停止)，惩罚频繁切换
        if done or truncated:  # 如果失败或超时
            reward = 0.0  # 无奖励
        else:  # 如果存活
            base_reward = 1.0  # 基础生存奖励
            stop_bonus = 0.5 if action == 1 else 0.0  # 使用动作1(停止)额外奖励
            switch_penalty = -0.1 if (action != 1 and x_dot_old != 0.0) else 0.0  # 频繁切换惩罚
            reward = base_reward + stop_bonus + switch_penalty  # 总奖励
        
        return self.state.copy(), reward, done, truncated  # 返回新状态、奖励、终止标志、截断标志

    def enable_render(self):  # 启用Pygame渲染
        self.render_enabled = True
        pygame.init()
        pygame.display.init()
        self.screen = pygame.display.set_mode((800, 500))
        pygame.display.set_caption("CartPole Test")
        self.clock = pygame.time.Clock()

    def render_game(self):  # 渲染画面（完整版，绘制小车和杆子）
        if not self.render_enabled or self.screen is None:  # 如果渲染未启用
            return

        # 清空屏幕
        self.screen.fill((240, 240, 240))  # 浅灰色背景

        # 获取状态
        x, x_dot, theta, theta_dot = self.state

        # 计算绘制位置
        scale = 80.0  # 缩放比例：80像素/米
        ground_y = 375  # 地面Y坐标（窗口高度的75%）
        cart_width = 80  # 小车宽度
        cart_height = 40  # 小车高度
        cart_x = 400 + x * scale  # 小车X坐标（窗口中心 + 偏移）
        cart_y = ground_y - cart_height  # 小车Y坐标

        # 绘制天空
        sky_rect = pygame.Rect(0, 0, 800, ground_y)
        pygame.draw.rect(self.screen, (200, 230, 255), sky_rect)  # 浅蓝色天空

        # 绘制地面
        ground_rect = pygame.Rect(0, ground_y, 800, 125)
        pygame.draw.rect(self.screen, (60, 120, 60), ground_rect)  # 深绿色地面

        # 绘制轨道
        pygame.draw.line(self.screen, (80, 80, 80), (0, ground_y), (800, ground_y), 4)

        # 绘制小车
        cart_rect = pygame.Rect(cart_x - cart_width // 2, cart_y, cart_width, cart_height)
        pygame.draw.rect(self.screen, (30, 100, 220), cart_rect)  # 蓝色车身
        pygame.draw.rect(self.screen, (20, 60, 150), cart_rect, 3)  # 深蓝色边框

        # 绘制轮子
        wheel_radius = 6
        wheel1_x = cart_x - cart_width // 3
        wheel2_x = cart_x + cart_width // 3
        wheel_y = cart_y + cart_height
        pygame.draw.circle(self.screen, (30, 30, 30), (wheel1_x, wheel_y), wheel_radius)
        pygame.draw.circle(self.screen, (30, 30, 30), (wheel2_x, wheel_y), wheel_radius)

        # 绘制杆子
        pole_length = self.length * scale  # 杆子像素长度
        pivot_x = cart_x
        pivot_y = cart_y
        pole_top_x = pivot_x + pole_length * np.sin(theta)
        pole_top_y = pivot_y - pole_length * np.cos(theta)
        pygame.draw.line(self.screen, (220, 50, 50), (pivot_x, pivot_y), (pole_top_x, pole_top_y), 6)

        # 绘制杆顶圆
        pygame.draw.circle(self.screen, (20, 20, 20), (int(pole_top_x), int(pole_top_y)), 8)
        pygame.draw.circle(self.screen, (100, 100, 100), (int(pole_top_x), int(pole_top_y)), 8, 2)

        # 绘制铰接点
        pygame.draw.circle(self.screen, (50, 50, 50), (pivot_x, pivot_y), 5)

        # 显示信息文本
        font = pygame.font.Font(None, 28)
        info_text = [
            f"Step: {self.step_count}/{self.max_steps}",
            f"Angle: {np.degrees(theta):+.2f}°"
        ]
        text_x, text_y = 15, 15
        for i, text in enumerate(info_text):
            text_surface = font.render(text, True, (30, 30, 30))
            self.screen.blit(text_surface, (text_x, text_y + i * 30))

        # 更新显示
        pygame.event.pump()
        pygame.display.flip()
        self.clock.tick(50)

    def close_game(self):  # 关闭游戏
        if self.render_enabled:
            pygame.display.quit()
            pygame.quit()
            self.render_enabled = False


# ==================== 人工操作主程序 ====================

if __name__ == '__main__':  # 主程序入口
    game = CartPoleGame()  # 创建游戏实例
    game.set_max_steps(1000)  # 设置最大步数为1000
    game.enable_render()  # 启用渲染
    state = game.reset_game(seed=None)  # 重置游戏状态
    
    print("="*60)
    print("CartPole 人工操作演示")
    print("="*60)
    print("按键说明：")
    print("  ←/A : 向左  |  →/D : 向右")
    print("  R : 重置  |  Q/ESC : 退出")
    print("="*60)
    
    running = True  # 游戏运行标志
    
    while running:  # 主游戏循环
        keys = pygame.key.get_pressed()  # 获取当前所有按键状态
        
        action = 1  # 默认动作：保持不动
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:  # 左键持续按下
            action = 0  # 向左移动
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:  # 右键持续按下
            action = 2  # 向右移动
        
        for event in pygame.event.get():  # 处理事件队列
            if event.type == pygame.QUIT:  # 关闭窗口
                running = False
            elif event.type == pygame.KEYDOWN:  # 按键事件
                if event.key == pygame.K_r:  # R键重置
                    state = game.reset_game(seed=None)
                    print(f"\n游戏已重置")
                elif event.key in [pygame.K_q, pygame.K_ESCAPE]:  # Q/ESC退出
                    running = False
        
        state, reward, done, truncated = game.step_game(action)  # 执行一步
        game.render_game()  # 渲染画面
        
        if done or truncated:  # 游戏结束（失败或超时）
            reason = "超出边界" if done else "达到最大步数"
            print(f"\n游戏结束！{reason} - 总步数: {game.step_count}")
            state = game.reset_game(seed=None)  # 自动重置
    
    game.close_game()  # 关闭游戏资源
    print("\n游戏已退出")