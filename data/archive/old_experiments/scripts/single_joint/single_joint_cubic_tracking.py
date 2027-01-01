from pathlib import Path
from datetime import datetime
from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)


import time
import csv

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def cube_interpolation(q0, qf, T, t):
    a0 = q0
    a1 = 0
    a2 = 3 * (qf - q0) / T**2
    a3 = -2 * (qf - q0) / T**3
    
    q1 = a0 + a1*t + a2*t**2 + a3*t**3
    q2 = a1 + 2*a2*t + 3*a3*t**2
    q3 = 2*a2 + 6*a3*t
    
    return q1, q2, q3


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

    # 1. 读取初始位置
    present_location = follower_robot.get_observation()

    joint = "shoulder_pan.pos"

    # 2. 设置轨迹规划参数
    q0 = present_location[joint]
    qf = q0 + 50.0

    T = 4.0
    dt = 0.06

    N = round(T / dt) + 1

    trajectory = []
    action = {k: v for k, v in present_location.items() if k.endswith(".pos")}

    print(f"初始位置：{q0:.3f}")
    print(f"目标位置：{qf:.3f}")
    print(f"规划时间：{T}s")
    print(f"采样点数：{N}")

    confirm = input("确认运动范围安全后，输入 y 执行：")

    if confirm.strip().lower() != "y":
        raise RuntimeError("已取消实验")

    # 3. 开始轨迹跟踪
    start = time.perf_counter()

    for i in range(N):

        loop_start = time.perf_counter()

        # 规划时间
        t = T if i == N - 1 else i * dt

        # 计算期望位置
        position,velocity,acceleration = cube_interpolation(q0, qf, T, t)

        # 发送目标位置
        action[joint] = position
        sent_action = follower_robot.send_action(action)

        # 获取反馈位置
        actual_position = follower_robot.get_observation()

        actual_time = time.perf_counter() - start

        sent = sent_action[joint]
        actual = actual_position[joint]

        # 计算跟踪误差
        error = position - actual

        # 保存当前采样数据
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

        # 控制循环周期
        elapsed = time.perf_counter() - loop_start

        if i < N - 1:
            next_t = T if i == N - 2 else (i + 1) * dt
            time.sleep(max(0, next_t - t - elapsed))

    # 4. 保存实验数据
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = DATA_DIR / f"single_joint_cubic_tracking_{timestamp}.csv"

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

    print("轨迹执行完成")
    print(f"共采集了 {len(trajectory)} 组数据")

finally:
    if follower_robot.is_connected:
        follower_robot.disconnect()
