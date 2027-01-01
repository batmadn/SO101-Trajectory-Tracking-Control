from pathlib import Path
import numpy as np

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
    "single_joint_quintic_tracking_*.csv",
    "quintic_tracking.csv"
)

print(f"读取数据文件：{csv_path}")

data = np.loadtxt(
    csv_path,
    delimiter=",",
    skiprows=1
)

errors = data[:, 5]

index = np.argmax(np.abs(errors))

print("最大误差索引：", index)
print("规划时间：", data[index, 0])
print("实际时间：", data[index, 1])
print("最大绝对误差：", abs(errors[index]))
print("对应期望速度：", data[index, 6])
print("对应期望加速度：", data[index, 7])
