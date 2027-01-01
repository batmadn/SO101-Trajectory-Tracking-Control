
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def find_latest_csv(pattern, legacy_name):

    candidates = list(DATA_DIR.glob(pattern))

    legacy_path = DATA_DIR / legacy_name

    if legacy_path.exists():
        candidates.append(legacy_path)

    if not candidates:
        raise FileNotFoundError(
            f"未在 {DATA_DIR} 中找到 {pattern} 数据文件"
        )

    return max(candidates, key=lambda p: p.stat().st_mtime)


pid_path = find_latest_csv(
    "single_joint_quintic_pid_tracking_*.csv",
    "multi_joint_trajectory_pid"
)

print(f"读取数据文件：{pid_path}")

# 图片名与来源 CSV 名一一对应，例如
# single_joint_quintic_pid_tracking_<时间戳>.csv -> single_joint_quintic_pid_plot_<时间戳>.png
plot_name = (
    pid_path.stem
    .replace("multi_joint_trajectory_pid", "single_joint_quintic_pid_tracking")
    .replace("_tracking", "_plot")
)

time_list = []
target_list = []
sent_list = []
actual_list = []
error_list = []

with open(pid_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        time_list.append(float(row["planned_time"]))
        target_list.append(float(row["target"]))
        sent_list.append(float(row["sent"]))
        actual_list.append(float(row["actual"]))
        error_list.append(float(row["error"]))

time_arr = np.array(time_list)
target_arr = np.array(target_list)
sent_arr = np.array(sent_list)
actual_arr = np.array(actual_list)
error_arr = np.array(error_list)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("Multi-joint Quintic Trajectory Tracking with PID")

# 左图：位置跟踪
axes[0].set_title("shoulder_pan.pos Tracking")
axes[0].plot(time_arr, target_arr, linestyle="--", label="Target")
axes[0].plot(time_arr, sent_arr, linestyle=":", label="Sent")
axes[0].plot(time_arr, actual_arr, label="Actual")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Position (deg)")
axes[0].grid(True)
axes[0].legend()

# 右图：误差
axes[1].set_title("shoulder_pan.pos Error")
axes[1].axhline(0, color="black", linestyle="--")
axes[1].plot(time_arr, error_arr, color="tab:red", label="Tracking Error")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Error (deg)")
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.savefig(
    DATA_DIR / f"{plot_name}.png",
    dpi=300
)
plt.show()
