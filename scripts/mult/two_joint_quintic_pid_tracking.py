from pathlib import Path
from datetime import datetime
from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)
import time
import numpy as np
import csv


# 数据目录：脚本位于 scripts/mult/ 下，向上两级即项目根目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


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

    # 所有关节，顺序与下面 delta_q 对应
    joints = [
        "shoulder_pan.pos",
        "wrist_roll.pos",
    ]

    # 每个关节的角位移（度），必须按实际限位、姿态和方向确认后修改
    delta_q = np.array([5.0, 5.0])

    # 每个关节独立 PID
    pids = [IncreamentalPID(0.5, 0, 0.02) for _ in joints]

    present_location = follower_robot.get_observation()

    print("\n========== 当前关节位置 ==========")
    for name, value in present_location.items():
        if name.endswith(".pos"):
            print(f"{name}: {value:.3f}")

    q0 = np.array([present_location[j] for j in joints], dtype=float)
    qf = q0 + delta_q

    # 保持所有 .pos 关节
    action = {
        key: float(value)
        for key, value in present_location.items()
        if key.endswith(".pos")
    }

    T = 3.0
    dt = 0.05
    N = round(T/dt) + 1

    print("\n========== 实验参数 ==========")
    print("关节：", joints)
    print("初始位置：", np.round(q0, 3))
    print("目标位置：", np.round(qf, 3))
    print("角位移：", delta_q)

    confirm = input("确认关节限位和运动范围安全后，输入 y 执行：")
    if confirm.strip().lower() != "y":
        raise RuntimeError("已取消实验")

    coefficients = calculate_coefficients(q0, qf, T)

    trajectory = []
    start = time.perf_counter()

    for i in range(N):
        loop_start = time.perf_counter()
        t = i * dt
        position, velocity, acceleration = quintic_interpolation(coefficients, t)

        actual_location = follower_robot.get_observation()
        actual = np.array([actual_location[j] for j in joints], dtype=float)

        u = np.array([
            pids[j].update(position[j], actual[j])
            for j in range(len(joints))
        ])

        q_cmd = position + u

        for j, name in enumerate(joints):
            action[name] = float(q_cmd[j])

        sent_action = follower_robot.send_action(action)
        sent = np.array([sent_action[name] for name in joints], dtype=float)

        actual_time = time.perf_counter() - start
        error = position - actual

        for j, name in enumerate(joints):
            trajectory.append([
                t,
                actual_time,
                name,
                position[j],
                u[j],
                sent[j],
                actual[j],
                error[j],
                velocity[j],
                acceleration[j]
            ])

        elapsed = time.perf_counter() - loop_start
        if elapsed < dt:
            time.sleep(dt - elapsed)

    # 分关节误差分析
    print("五次多项式 + 全关节 PID 轨迹跟踪完成")
    print(f"共采集 {len(trajectory)} 组数据")

    for name in joints:
        errors = np.array([
            row[7] for row in trajectory if row[2] == name
        ])
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))
        max_abs_error = np.max(np.abs(errors))
        final_error = errors[-1]
        print(f"\n{name}")
        print(f"MAE: {mae:.6f}°")
        print(f"RMSE: {rmse:.6f}°")
        print(f"Max Error: {max_abs_error:.6f}°")
        print(f"Final Error: {final_error:.6f}°")

    # 保存 CSV：按时间戳命名，保存到项目 data 目录，不会覆盖历史数据
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = DATA_DIR / f"two_joint_quintic_pid_tracking_{timestamp}.csv"

    with open(file_path, "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "planned_time",
            "actual_time",
            "joint",
            "target",
            "pid_u",
            "sent",
            "actual",
            "error",
            "target_velocity",
            "target_acceleration"
        ])
        writer.writerows(trajectory)

    print(f"实验数据保存成功：{file_path}")

finally:
    follower_robot.disconnect()