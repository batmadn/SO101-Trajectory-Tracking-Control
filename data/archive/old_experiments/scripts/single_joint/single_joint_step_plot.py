from pathlib import Path


import csv
import matplotlib.pyplot as plot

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


csv_path = find_latest_csv(
    "single_joint_step_tracking_*.csv",
    "step_response.csv"
)

print(f"读取数据文件：{csv_path}")

# 图片名与来源 CSV 名一一对应，例如
# single_joint_step_tracking_<时间戳>.csv -> single_joint_step_plot_<时间戳>.png
plot_name = (
    csv_path.stem
    .replace("step_response", "single_joint_step_tracking")
    .replace("_tracking", "_plot")
)

times = []
target = []
error = []
actual = []

# 读取实验数据
with open(
    csv_path,
    "r"
) as f:

    reader = csv.reader(f)
    next(reader)

    for row in reader:
        times.append(float(row[0]))
        target.append(float(row[1]))
        error.append(float(row[3]))
        actual.append(float(row[2]))

# 第一张图：阶跃响应曲线
plot.figure()

plot.plot(times, target, label="Target", linestyle="--")
plot.plot(times, actual, label="Actual")

plot.xlabel("Time (s)")
plot.ylabel("Position (deg)")
plot.title("Joint Step Response")

plot.legend()
plot.grid()
plot.tight_layout()

plot.savefig(
    DATA_DIR / f"{plot_name}.png",
    dpi=300
)

# 第二张图：位置误差曲线
plot.figure()

plot.plot(times, error, label="Position Error")

plot.axhline(y=0, color="black", linestyle="--")

plot.xlabel("Time (s)")
plot.ylabel("Error (deg)")
plot.title("Joint Position Error")

plot.legend()
plot.grid()
plot.tight_layout()

plot.savefig(
    DATA_DIR / f"{plot_name.replace('_step_plot', '_step_error_plot')}.png",
    dpi=300
)

# 同时显示两张图
plot.show()
