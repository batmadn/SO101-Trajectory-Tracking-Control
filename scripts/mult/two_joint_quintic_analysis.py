import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# 数据目录：脚本位于 scripts/mult/ 下，向上两级即项目根目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 如需分析指定文件，把这里改成具体路径；留 None 时自动选择最新一次双关节跟踪数据
TRACKING_CSV = None


def find_latest_tracking_csv():

    candidates = list(DATA_DIR.glob("two_joint_quintic_tracking_*.csv"))
    candidates.extend(DATA_DIR.glob("multi_quintic_tracking_*.csv"))

    if not candidates:
        raise FileNotFoundError(
            f"未在 {DATA_DIR} 中找到双关节跟踪 CSV 文件"
        )

    return max(candidates, key=lambda p: p.stat().st_mtime)


csv_path = (
    Path(TRACKING_CSV)
    if TRACKING_CSV is not None
    else find_latest_tracking_csv()
)

print(f"读取数据文件：{csv_path}")

# 图片名与来源 CSV 名一一对应，例如
# two_joint_quintic_tracking_<时间戳>.csv -> two_joint_quintic_analysis_<时间戳>.png
fig_name = (
    csv_path.stem
    .replace("multi_quintic_tracking_", "two_joint_quintic_tracking_")
    .replace("_tracking", "_analysis")
)

data = np.genfromtxt(
    csv_path,
    delimiter=",",
    names=True,
    dtype=None,
    encoding="utf-8"
)

joint_names = np.unique(data["joint"])

for joint in joint_names:

    # 筛选当前关节的数据
    joint_data = data[data["joint"] == joint]

    # 获取误差和时间
    errors = joint_data["error"]
    times = joint_data["actual_time"]

    MAE = np.mean(np.abs(errors))
    RMSE = np.sqrt(np.mean(errors**2))
    max_error = np.max(np.abs(errors))
    final_error = abs(errors[-1])

    intervals = np.diff(times)
    mean_dt = np.mean(intervals)

    print(f"\n========== {joint} ==========")

    print(f"MAE:         {MAE:.6f} deg")
    print(f"RMSE:        {RMSE:.6f} deg")
    print(f"Max Error:   {max_error:.6f} deg")
    print(f"Final Error: {final_error:.6f} deg")
    print(f"Mean dt:     {mean_dt:.6f} s")
    print(f"Samples:     {len(errors)}")

fig, axes = plt.subplots(
    len(joint_names),
    2,
    figsize=(13, 7),
    squeeze=False
)

for i, joint in enumerate(joint_names):

    joint_data = data[data["joint"] == joint]

    planned_time = joint_data["planned_time"]
    actual_time = joint_data["actual_time"]

    target = joint_data["target"]
    sent = joint_data["sent"]
    actual = joint_data["actual"]
    errors = joint_data["error"]

    # 1. 关节轨迹对比
    axes[i, 0].plot(
        planned_time,
        target,
        linestyle="--",
        label="Target"
    )

    axes[i, 0].plot(
        planned_time,
        sent,
        linestyle=":",
        label="Sent"
    )

    axes[i, 0].plot(
        actual_time,
        actual,
        label="Actual"
    )

    axes[i, 0].set_title(joint + " Tracking")
    axes[i, 0].set_xlabel("Time (s)")
    axes[i, 0].set_ylabel("Position (deg)")
    axes[i, 0].legend()
    axes[i, 0].grid(True)

    # 2. 跟踪误差
    axes[i, 1].plot(
        planned_time,
        errors,
        color="red",
        label="Tracking Error"
    )

    axes[i, 1].axhline(
        y=0,
        color="black",
        linestyle="--"
    )

    axes[i, 1].set_title(joint + " Error")
    axes[i, 1].set_xlabel("Time (s)")
    axes[i, 1].set_ylabel("Error (deg)")
    axes[i, 1].legend()
    axes[i, 1].grid(True)

fig.suptitle(
    "Two-Joint Quintic Trajectory Tracking"
)

plt.tight_layout()

plt.savefig(
    DATA_DIR / f"{fig_name}.png",
    dpi=300
)

print(
    "对比图已保存：",
    DATA_DIR / f"{fig_name}.png"
)

plt.show()