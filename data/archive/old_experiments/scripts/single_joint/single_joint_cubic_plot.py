from pathlib import Path
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def cubic_interpolation(q0, qf, T, t):
    a0 = q0
    a1 = 0
    a2 = 3 * (qf - q0) / T**2
    a3 = -2 * (qf - q0) / T**3


    q1 = a0 + a1*t + a2*t**2 + a3*t**3
    q2 = a1 + 2*a2*t + 3*a3*t**2
    q3 = 2*a2 + 6*a3*t

    return q1, q2, q3


q0 = 20.0
qf = 50.0
T = 3.0
dt = 0.05

trajectory = []
N = round(T / dt) + 1

for i in range(N):
    t = i * dt
    position, velocity, acceleration = cubic_interpolation(q0, qf, T, t)

    trajectory.append([t, position, velocity, acceleration])

times = [row[0] for row in trajectory]
positions = [row[1] for row in trajectory]
velocities = [row[2] for row in trajectory]
accelerations = [row[3] for row in trajectory]

fig, axes = plt.subplots(3, 1, figsize=(9, 10))

axes[0].plot(times, positions, color="blue")
axes[0].set_title("Cubic Polynomial Trajectory")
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
    DATA_DIR / "single_joint_cubic_plot.png",
    dpi=300
)
plt.show()
