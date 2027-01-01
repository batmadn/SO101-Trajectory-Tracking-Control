import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PID_CSV = None


def find_latest_pid_csv():

    candidates = []
    candidates.extend(DATA_DIR.glob("two_joint_quintic_pid_tracking_*.csv"))
    candidates.extend(DATA_DIR.glob("multi_joint_pid_tracking_*.csv"))
    candidates.extend(DATA_DIR.glob("multi_joint_trajectory_pid*.csv"))

    legacy = DATA_DIR / "all_joint_trajectory_pid.csv"
    if legacy.exists():
        candidates.append(legacy)

    if not candidates:
        raise FileNotFoundError(f"未在 {DATA_DIR} 中找到 PID 轨迹 CSV 文件")

    return max(candidates, key=lambda p: p.stat().st_mtime)


pid_path = Path(PID_CSV) if PID_CSV is not None else find_latest_pid_csv()
print(f"读取数据文件：{pid_path}")

joints = ["shoulder_pan.pos", "wrist_roll.pos"]

data = {
    j: {
        "t": [],
        "pid_u": [],
        "target": [],
        "sent": [],
        "actual": [],
        "error": []
    }
    for j in joints
}

with open(pid_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        j = row["joint"]
        if j not in data:
            continue
        data[j]["t"].append(float(row["planned_time"]))
        data[j]["pid_u"].append(float(row["pid_u"]))
        data[j]["target"].append(float(row["target"]))
        data[j]["sent"].append(float(row["sent"]))
        data[j]["actual"].append(float(row["actual"]))
        data[j]["error"].append(float(row["error"]))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("PID Compensation pid_u over Time")

for idx, j in enumerate(joints):
    t = np.array(data[j]["t"])
    pid_u = np.array(data[j]["pid_u"])

    axes[idx].plot(t, pid_u, label="pid_u", color="tab:purple")
    axes[idx].axhline(0, color="black", linestyle="--")
    axes[idx].set_title(f"{j} PID Compensation")
    axes[idx].set_xlabel("Time (s)")
    axes[idx].set_ylabel("pid_u (deg)")
    axes[idx].grid(True)
    axes[idx].legend()

    print(f"\n{j}")
    print(f"pid_u max:   {np.max(pid_u):.6f}°")
    print(f"pid_u min:   {np.min(pid_u):.6f}°")
    print(f"pid_u final: {pid_u[-1]:.6f}°")

plt.tight_layout()
fig_path = DATA_DIR / "multi_joint_pid_u.png"
fig.savefig(fig_path, dpi=300)
print(f"\n图已保存：{fig_path}")
plt.show()