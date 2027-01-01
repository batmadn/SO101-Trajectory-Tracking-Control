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
    "single_joint_linear_tracking_*.csv",
    "linear_tracking.csv"
)

print(f"读取数据文件：{csv_path}")

data = np.loadtxt(
    csv_path,
    delimiter=",",
    skiprows=1
)

errors = data[:, 5]

MAE = np.mean(np.abs(errors))
RMSE = np.sqrt(np.mean(errors ** 2))
max_error = np.max(np.abs(errors))

# 提取实际采样时间
times = data[:, 1]

# 计算相邻采样时间的差值
intervals = np.diff(times)

# 计算平均采样周期
mean_dt = np.mean(intervals)

# 计算平均采样频率
frequency = 1 / mean_dt

print(f"平均采样周期：{mean_dt:.6f} s")
print(f"平均采样频率：{frequency:.3f} Hz")

print(f"平均绝对误差 MAE：{MAE:.4f}°")
print(f"均方根误差 RMSE：{RMSE:.4f}°")
print(f"最大绝对误差：{max_error:.4f}°")
