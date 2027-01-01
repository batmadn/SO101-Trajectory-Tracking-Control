from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# 数据目录：脚本位于 scripts/mult/ 下，向上两级即项目根目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def quintic_interpolation(q0, qf, T, t):

    tau = t / T

    position = q0 + (qf - q0) * (
        10*tau**3 - 15*tau**4 + 6*tau**5
    )

    velocity = ((qf - q0) / T) * (
        30*tau**2 - 60*tau**3 + 30*tau**4
    )

    acceleration = ((qf - q0) / T**2) * (
        60*tau - 180*tau**2 + 120*tau**3
    )

    return position, velocity, acceleration

q0 = np.array([20.0, 30.0, -15.0])
qf = np.array([30.0, 45.0, -25.0])

T = 3.0
dt = 0.05

N = round(T / dt) + 1
times = np.linspace(0, T, N).reshape(-1, 1)

positions, velocities, accelerations = quintic_interpolation(
    q0, qf, T, times
)
print("位置矩阵维度：", positions.shape)
print("速度矩阵维度：", velocities.shape)
print("加速度矩阵维度：", accelerations.shape)

print("初始位置：", positions[0])
print("终止位置：", positions[-1])

print("初始速度：", velocities[0])
print("终止速度：", velocities[-1])

print("初始加速度：", accelerations[0])
print("终止加速度：", accelerations[-1])

joint_names = ["Joint 1", "Joint 2", "Joint 3"]

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

for i, name in enumerate(joint_names):

    axes[0].plot(
        times.ravel(), positions[:, i], label=name
    )

    axes[1].plot(
        times.ravel(), velocities[:, i], label=name
    )

    axes[2].plot(
        times.ravel(), accelerations[:, i], label=name
    )

axes[0].set_ylabel("Position (deg)")
axes[1].set_ylabel("Velocity (deg/s)")
axes[2].set_ylabel("Acceleration (deg/s²)")
axes[2].set_xlabel("Time (s)")

for ax in axes:
    ax.legend()
    ax.grid(True)

fig.suptitle("Multi-Joint Quintic Polynomial Trajectory")

plt.tight_layout()

plt.savefig(
    DATA_DIR / "multi_joint_quintic_plot.png",
    dpi=300
)

plt.show()