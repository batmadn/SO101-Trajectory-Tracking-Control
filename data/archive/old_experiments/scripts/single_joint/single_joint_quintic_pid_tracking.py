from pathlib import Path
from datetime import datetime
from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)
import time
import numpy as np
import csv


# 数据目录：脚本位于 scripts/single_joint/ 下，向上两级即项目根目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


# 导入机器人配置，并创建机器人类
follower_config = SO101FollowerConfig(
    port="/dev/so101_follower",
    id="so101_follower_v2",
    use_degrees=True
)
follower_robot = SO101Follower(follower_config)


# 用类创建pid，采用增量式pid获得位置控制量，更新误差，实际位置可以从机器人获得，期望位置及目标位置用五次插项式获得
class IncreamentalPID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.u = 0.0
        self.e1 = 0.0
        self.e2 = 0.0

    def update(self, target, actuall):
        error = target - actuall

        delta_u = (
            self.kp * (error - self.e1)
            + self.ki * error
            + self.kd * (error - 2 * self.e1 + self.e2)
        )
        self.u += delta_u
        self.e2, self.e1 = self.e1, error

        return self.u                     # 更新位置控制量


# 求解五次多项式系数
def calculate_coefficients(q0, qf, T):
    a0 = q0
    a1 = np.zeros_like(q0)
    a2 = np.zeros_like(q0)
    A = np.array([
        [T**3, T**4, T**5],
        [3*T**2, 4*T**3, 5*T**4],
        [6*T, 12*T**2, 20*T**3]
    ])

    b = np.array([
        qf - q0,
        np.zeros_like(q0),
        np.zeros_like(q0)
    ])

    a3, a4, a5 = np.linalg.solve(A, b)

    return a0, a1, a2, a3, a4, a5


# 五次插值获得期望位置，速度，加速度
def quintic_interpolation(coefficients, t):
    a0, a1, a2, a3, a4, a5 = coefficients

    position = (
        a0 + a1*t + a2*t**2
        + a3*t**3 + a4*t**4 + a5*t**5
    )

    velocity = (
        a1 + 2*a2*t + 3*a3*t**2
        + 4*a4*t**3 + 5*a5*t**4
    )

    acceleration = (
        2*a2 + 6*a3*t
        + 12*a4*t**2 + 20*a5*t**3
    )
    return position, velocity, acceleration


# 连接机器人
try:
    follower_robot.connect(calibrate=False)
    if not follower_config.use_degrees:
        raise RuntimeError("当前不是角度模式")

    if not follower_robot.is_calibrated:
        raise RuntimeError("机械臂校准异常")

    joints = "shoulder_pan.pos"
    # 定义pid类
    pid = IncreamentalPID(0.8, 0.1, 0.05)
    # 获取当前位置，方便后续传入pid中
    present_location = follower_robot.get_observation()
    q0 = present_location[joints]
    qf = q0 + 5
    T = 3.0
    dt = 0.05
    N = round(T/dt) + 1
    confirm = input("确认关节限位和运动范围安全后，输入 y 执行：")
    if confirm.strip().lower() != "y":
        raise RuntimeError("已取消实验")

    coefficients = calculate_coefficients(q0, qf, T)

    trajectory = []
    start = time.perf_counter()

    for i in range(N):
        loop_start = time.perf_counter()
        t = i * dt
        position, velocity, acceleration = quintic_interpolation(coefficients, t)  # 获得期望位置

        actual_location = follower_robot.get_observation()
        actual = actual_location[joints]

        u = pid.update(position, actual)
        q_cmd = position + u

        follower_robot.send_action({joints: q_cmd})

        actual_time = time.perf_counter() - start
        error = position - actual

        trajectory.append([
            t,
            actual_time,
            position,
            u,
            q_cmd,
            actual,
            error,
            velocity,
            acceleration
        ])

        elapsed = time.perf_counter() - loop_start
        if elapsed < dt:
            time.sleep(dt - elapsed)

    # 误差分析
    errors = np.array([row[6] for row in trajectory])

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    max_abs_error = np.max(np.abs(errors))
    final_error = errors[-1]

    print("五次多项式 + PID 轨迹跟踪完成")
    print(f"共采集 {len(trajectory)} 组数据")
    print(f"MAE: {mae:.6f}°")
    print(f"RMSE: {rmse:.6f}°")
    print(f"Max Error: {max_abs_error:.6f}°")
    print(f"Final Error: {final_error:.6f}°")

    # 保存 CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = DATA_DIR / f"single_joint_quintic_pid_tracking_{timestamp}.csv"

    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "planned_time",
            "actual_time",
            "target",
            "pid_u",
            "sent",
            "actual",
            "error",
            "target_velocity",
            "target_acceleration"
        ])
        writer.writerows(trajectory)

finally:
    follower_robot.disconnect()





