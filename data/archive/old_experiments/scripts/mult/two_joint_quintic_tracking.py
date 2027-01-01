from pathlib import Path
from datetime import datetime

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)

import numpy as np
import time
import csv


# ==============================
# 1. 实验参数
# ==============================

# 数据目录：脚本位于 scripts/mult/ 下，向上两级即项目根目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan.pos",
    "wrist_roll.pos"
]

DELTA_Q = np.array([5.0, 3.0])

T = 3.0
DT = 0.05


# ==============================
# 2. 求解五次多项式系数
# ==============================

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


# ==============================
# 3. 五次多项式轨迹计算
# ==============================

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


# ==============================
# 4. 机械臂主程序
# ==============================

def main():

    follower_config = SO101FollowerConfig(
        port="/dev/so101_follower",
        id="so101_follower_v2",
        use_degrees=True
    )

    robot = SO101Follower(follower_config)

    trajectory = []

    try:

        # ==========================
        # 5. 连接机械臂
        # ==========================

        robot.connect(calibrate=False)

        if not follower_config.use_degrees:
            raise RuntimeError("当前不是角度模式")

        if not robot.is_calibrated:
            raise RuntimeError("机械臂校准异常")

        present_location = robot.get_observation()

        # ==========================
        # 6. 输出机械臂状态与校准信息
        # ==========================

        print("\n========== 机械臂状态 ==========")

        print("连接状态：", robot.is_connected)
        print("校准状态：", robot.is_calibrated)
        print("角度模式：", follower_config.use_degrees)

        print("\n========== 机械臂校准信息 ==========")

        for name, calibration in robot.calibration.items():

            print(name, calibration)

        print(
            "\n最大相对目标限制：",
            follower_config.max_relative_target
        )

        print("\n========== 当前关节位置 ==========")

        for name, value in present_location.items():

            if name.endswith(".pos"):
                print(f"{name}: {value:.3f}")

        # ==========================
        # 7. 获取初始位置与目标位置
        # ==========================

        q0 = np.array([
            present_location[name]
            for name in JOINTS
        ], dtype=float)

        qf = q0 + DELTA_Q

        # 保持其他关节的位置
        action = {
            key: float(value)
            for key, value in present_location.items()
            if key.endswith(".pos")
        }

        N = round(T / DT) + 1

        times = np.linspace(0, T, N)

        print("\n========== 实验参数 ==========")

        print("控制关节：", JOINTS)
        print("初始位置：", np.round(q0, 3))
        print("目标位置：", np.round(qf, 3))
        print("角位移：", DELTA_Q)
        print(f"规划时间：{T}s")
        print(f"采样周期：{DT}s")
        print(f"采样点数：{N}")

        # ==========================
        # 8. 提前生成全部轨迹
        # ==========================

        coefficients = calculate_coefficients(
            q0, qf, T
        )

        positions = []
        velocities = []
        accelerations = []

        for t in times:

            p, v, a = quintic_interpolation(
                coefficients, t
            )

            positions.append(p)
            velocities.append(v)
            accelerations.append(a)

        positions = np.array(positions)
        velocities = np.array(velocities)
        accelerations = np.array(accelerations)

        max_velocity = 1.875 * np.abs(DELTA_Q) / T
        max_acceleration = (
            10 / np.sqrt(3) * np.abs(DELTA_Q) / T**2
        )

        print("\n========== 轨迹信息 ==========")

        print("位置矩阵维度：", positions.shape)
        print("速度矩阵维度：", velocities.shape)
        print("加速度矩阵维度：", accelerations.shape)

        print("最小位置：", np.min(positions, axis=0))
        print("最大位置：", np.max(positions, axis=0))

        print("理论峰值速度：", max_velocity)
        print("理论峰值加速度：", max_acceleration)

        confirm = input(
            "\n确认运动范围及当前姿态安全后，输入 y 执行："
        )

        if confirm.strip().lower() != "y":

            print("已取消实验")

            return

        # ==========================
        # 9. 多关节轨迹跟踪
        # ==========================

        print("\n开始多关节同步轨迹跟踪")

        start = time.perf_counter()

        for i in range(N):

            t = times[i]

            deadline = start + t

            remaining = deadline - time.perf_counter()

            if remaining > 0:

                time.sleep(remaining)

            position = positions[i]
            velocity = velocities[i]
            acceleration = accelerations[i]

            # NumPy向量转换为字典
            for name, value in zip(JOINTS, position):

                action[name] = float(value)

            # 同一次调用下发所有关节指令
            sent_action = robot.send_action(action)

            # 获取实际反馈
            actual_position = robot.get_observation()

            actual_time = time.perf_counter() - start

            sent = np.array([
                sent_action[name]
                for name in JOINTS
            ])

            actual = np.array([
                actual_position[name]
                for name in JOINTS
            ])

            # 计算跟踪误差
            error = position - actual

            # 分别记录每个关节的数据
            for j, name in enumerate(JOINTS):

                trajectory.append([
                    t,
                    actual_time,
                    name,
                    position[j],
                    sent[j],
                    actual[j],
                    error[j],
                    velocity[j],
                    acceleration[j]
                ])

        # ==========================
        # 10. 输出实验结果
        # ==========================

        print("\n========== 实验结果 ==========")

        print("五次多项式轨迹跟踪完成")
        print(f"采集时刻数量：{N}")
        print(f"关节记录数量：{len(trajectory)}")

        for name, value in zip(JOINTS, error):

            print(
                f"{name} 终点绝对误差："
                f"{abs(value):.6f}°"
            )

    finally:

        # ==========================
        # 11. 断开机械臂并保存数据
        # ==========================

        try:

            if robot.is_connected:

                robot.disconnect()

                print("机械臂已断开连接")

        finally:

            if trajectory:

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                file_path = (
                    DATA_DIR /
                    f"two_joint_quintic_tracking_{timestamp}.csv"
                )

                with open(
                    file_path, "x", newline=""
                ) as f:

                    writer = csv.writer(f)

                    writer.writerow([
                        "planned_time",
                        "actual_time",
                        "joint",
                        "target",
                        "sent",
                        "actual",
                        "error",
                        "target_velocity",
                        "target_acceleration"
                    ])

                    writer.writerows(trajectory)

                print(f"实验数据保存成功：{file_path}")


if __name__ == "__main__":

    main()