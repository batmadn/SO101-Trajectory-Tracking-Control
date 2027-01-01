from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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


# 2. 计算当前位置、速度、加速度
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


# 3. 设置实验参数
q0 = 20.0
qf = 50.0
T = 3.0
dt = 0.05

N = round(T / dt) + 1
trajectory = []


# 4. 提前计算多项式系数
coefficients = calculate_coefficients(q0, qf, T)

print("五次多项式系数：", coefficients)


# 5. 循环生成轨迹数据
for i in range(N):
    t = i * dt

    position, velocity, acceleration = quintic_interpolation(
        coefficients, t
    )

    trajectory.append([
        t, position, velocity, acceleration
    ])


# 6. 转换为NumPy数组
data = np.array(trajectory)

times = data[:, 0]
positions = data[:, 1]
velocities = data[:, 2]
accelerations = data[:, 3]


# 7. 验证边界条件
print("初始状态：", data[0])
print("中间状态：", data[N // 2])
print("终止状态：", data[-1])
print("采样点数：", len(data))


# 8. 绘制轨迹曲线
fig, axes = plt.subplots(3, 1, figsize=(9, 10))

axes[0].plot(times, positions, color="blue")
axes[0].set_title("Quintic Polynomial Trajectory")
axes[0].set_ylabel("Position (deg)")

axes[1].plot(times, velocities, color="orange")
axes[1].set_ylabel("Velocity (deg/s)")

axes[2].plot(times, accelerations, color="green")
axes[2].set_ylabel("Acceleration (deg/s^2)")
axes[2].set_xlabel("Time (s)")

for ax in axes:
    ax.grid(True)

plt.tight_layout()

plt.savefig(
    DATA_DIR / "single_joint_quintic_plot.png",
    dpi=300
)

plt.show()
