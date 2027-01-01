from pathlib import Path
from datetime import datetime
from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)


import numpy as np
import time
import csv

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# 1. 求解五次多项式系数
def calculate_coefficients(q0, qf, T):
    a0 = q0
    a1 = 0
    a2 = 0

    A = np.array([
        [T**3, T**4, T**5],
        [3*T**2, 4*T**3, 5*T**4],
        [6*T, 12*T**2, 20*T**3]
    ])

    b = np.array([
        qf - q0,
        0,
        0
    ])

    a3, a4, a5 = np.linalg.solve(A, b)

    return a0, a1, a2, a3, a4, a5


# 2. 五次多项式轨迹计算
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


# 3. 机械臂配置
follower_config = SO101FollowerConfig(
    port="/dev/so101_follower",
    id="so101_follower_v2"
)

follower_robot = SO101Follower(follower_config)

try:
    follower_robot.connect(calibrate=False)

    if not follower_config.use_degrees:
        raise RuntimeError("当前不是角度模式")

    if not follower_robot.is_calibrated:
        raise RuntimeError("机械臂校准异常")

    # 4. 获取当前位置
    present_location = follower_robot.get_observation()

    joint = "shoulder_pan.pos"

    # 5. 实验参数
    q0 = present_location[joint]
    qf = q0 + 10.0

    T = 3.0
    dt = 0.05

    N = round(T / dt) + 1

    trajectory = []

    # 仅保留关节位置字段
    action = {
        key: value
        for key, value in present_location.items()
        if key.endswith(".pos")
    }

    print(f"控制关节：{joint}")
    print(f"初始位置：{q0:.3f}°")
    print(f"目标位置：{qf:.3f}°")
    print(f"规划时间：{T}s")
    print(f"采样周期：{dt}s")
    print(f"采样点数：{N}")

    # 检查实际关节限位与运动空间后确认
    confirm = input("确认关节限位和运动范围安全后，输入 y 执行：")

    if confirm.strip().lower() != "y":
        raise RuntimeError("已取消实验")

    # 6. 提前计算多项式系数
    coefficients = calculate_coefficients(q0, qf, T)

    print("轨迹系数：", coefficients)
    print("开始五次多项式轨迹跟踪实验")

    start = time.perf_counter()

    # 7. 轨迹控制循环
    for i in range(N):

        loop_start = time.perf_counter()

        # 规划时间
        t = i * dt

        # 计算期望位置、速度、加速度
        position, velocity, acceleration = (
            quintic_interpolation(coefficients, t)
        )

        # 下发目标位置
        action[joint] = position

        sent_action = follower_robot.send_action(action)

        # 读取实际位置
        actual_position = follower_robot.get_observation()

        actual_time = time.perf_counter() - start

        sent = sent_action[joint]
        actual = actual_position[joint]

        # 计算轨迹跟踪误差
        error = position - actual

        # 记录实验数据
        trajectory.append([
            t,
            actual_time,
            position,
            sent,
            actual,
            error,
            velocity,
            acceleration
        ])

        # 控制采样周期
        elapsed = time.perf_counter() - loop_start

        if i < N - 1:
            time.sleep(max(0, dt - elapsed))

    # 8. 保存实验数据
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = DATA_DIR / f"single_joint_quintic_tracking_{timestamp}.csv"

    with open(
        file_path,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "planned_time",
            "actual_time",
            "target",
            "sent",
            "actual",
            "error",
            "target_velocity",
            "target_acceleration"
        ])

        writer.writerows(trajectory)

    print("五次多项式轨迹跟踪完成")
    print(f"共采集了 {len(trajectory)} 组数据")
    print(f"终点绝对误差：{abs(trajectory[-1][5]):.6f}°")

finally:
    if follower_robot.is_connected:
        follower_robot.disconnect()
