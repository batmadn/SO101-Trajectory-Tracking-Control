from pathlib import Path
import matplotlib.pyplot as plot

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def linear_interpolation(q0, qf, T, t):
    qd = q0 + t / T * (qf - q0)
    v0 = (qf - q0) / T
    ad = 0.0

    return qd, v0, ad


# 轨迹规划参数
q0 = 20.0
qf = 50.0
T = 3.0
dt = 0.5

trajectory = []
N = round(T / dt) + 1

# 生成轨迹
for i in range(N):
    t = i * dt

    position, velocity, acceleration = linear_interpolation(q0, qf, T, t)

    trajectory.append([t, position, velocity, acceleration])


# 提取数据
times = [row[0] for row in trajectory]
position = [row[1] for row in trajectory]
velocity = [row[2] for row in trajectory]
acceleration = [row[3] for row in trajectory]


# 绘图
plot.figure(figsize=(9, 8))

# 位置曲线
plot.subplot(3, 1, 1)
plot.plot(times, position, marker="o", color="blue")
plot.ylabel("Position (deg)")
plot.title("Linear Interpolation Trajectory")
plot.grid(True)

# 速度曲线
plot.subplot(3, 1, 2)
plot.plot(times, velocity, marker="o", color="green")
plot.ylabel("Velocity (deg/s)")
plot.grid(True)

# 加速度曲线
plot.subplot(3, 1, 3)
plot.plot(times, acceleration, marker="o", color="red")
plot.xlabel("Time (s)")
plot.ylabel("Acceleration (deg/s²)")
plot.grid(True)

plot.tight_layout()

plot.savefig(
    DATA_DIR / "single_joint_linear_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plot.show()
