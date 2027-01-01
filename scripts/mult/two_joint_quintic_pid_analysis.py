import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# 数据目录：脚本位于 scripts/mult/ 下，向上两级即项目根目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 如需分析指定文件，把这里改成具体路径；留 None 时自动选择最新一次 PID 实验数据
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
        raise FileNotFoundError(
            f"未在 {DATA_DIR} 中找到 PID 轨迹 CSV 文件"
        )

    return max(candidates, key=lambda p: p.stat().st_mtime)


pid_path = (
    Path(PID_CSV) if PID_CSV is not None else find_latest_pid_csv()
)

print(f"读取数据文件：{pid_path}")

# 图片名与来源 CSV 名一一对应，例如
# two_joint_quintic_pid_tracking_<时间戳>.csv -> two_joint_quintic_pid_analysis_<时间戳>.png
fig_name = (
    pid_path.stem
    .replace("multi_joint_pid_tracking_", "two_joint_quintic_pid_tracking_")
    .replace("all_joint_trajectory_pid", "two_joint_quintic_pid_tracking")
    .replace("_tracking", "_analysis")
)

joints = ["shoulder_pan.pos", "wrist_roll.pos"]

data = {
    j: {
        "t": [],
        "target": [],
        "sent": [],
        "actual": [],
        "error": [],
        "pid_u": []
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
        data[j]["target"].append(float(row["target"]))
        data[j]["sent"].append(float(row["sent"]))
        data[j]["actual"].append(float(row["actual"]))
        data[j]["error"].append(float(row["error"]))
        data[j]["pid_u"].append(float(row["pid_u"]))

# 2x2 布局：上行一个关节，下行另一个关节；左列位置跟踪，右列误差
fig, axes = plt.subplots(2, 2, figsize=(15, 8))
fig.suptitle("Two-Joint Quintic Trajectory Tracking with PID")

for row_idx, j in enumerate(joints):
    t = np.array(data[j]["t"])
    target = np.array(data[j]["target"])
    sent = np.array(data[j]["sent"])
    actual = np.array(data[j]["actual"])
    error = np.array(data[j]["error"])

    # 左图：位置跟踪
    axes[row_idx, 0].set_title(f"{j} Tracking")
    axes[row_idx, 0].plot(t, target, linestyle="--", label="Target")
    axes[row_idx, 0].plot(t, sent, linestyle=":", label="Sent")
    axes[row_idx, 0].plot(t, actual, label="Actual")
    axes[row_idx, 0].set_xlabel("Time (s)")
    axes[row_idx, 0].set_ylabel("Position (deg)")
    axes[row_idx, 0].grid(True)
    axes[row_idx, 0].legend()

    # 右图：误差
    axes[row_idx, 1].set_title(f"{j} Error")
    axes[row_idx, 1].axhline(0, color="black", linestyle="--")
    axes[row_idx, 1].plot(t, error, color="tab:red", label="Tracking Error")
    axes[row_idx, 1].set_xlabel("Time (s)")
    axes[row_idx, 1].set_ylabel("Error (deg)")
    axes[row_idx, 1].grid(True)
    axes[row_idx, 1].legend()

plt.tight_layout()

fig_path = DATA_DIR / f"{fig_name}.png"
fig.savefig(fig_path, dpi=300)
print(f"跟踪误差图已保存：{fig_path}")

plt.show()