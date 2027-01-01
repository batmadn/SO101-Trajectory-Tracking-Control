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


def analyze_tracking(file_path):

    data = np.loadtxt(
        file_path,
        delimiter=",",
        skiprows=1
    )

    times = data[:, 1]
    errors = data[:, 5]

    final_error = np.abs(errors[-1])

    MAE = np.mean(np.abs(errors))

    RMSE = np.sqrt(np.mean(errors**2))

    max_error = np.max(np.abs(errors))

    intervals = np.diff(times)

    mean_dt = np.mean(intervals)

    print(f"{Path(file_path).stem}：位移 {data[-1, 2] - data[0, 2]:.2f}°，末点时间 {data[-1, 0]:.3f} s")

    return {
        "final_error": final_error,
        "MAE": MAE,
        "RMSE": RMSE,
        "max_error": max_error,
        "mean_dt": mean_dt
    }


# 读取三种轨迹的实验数据
linear = analyze_tracking(
    find_latest_csv(
        "single_joint_linear_tracking_*.csv",
        "linear_tracking.csv"
    )
)

cubic = analyze_tracking(
    find_latest_csv(
        "single_joint_cubic_tracking_*.csv",
        "cubic_tracking.csv"
    )
)

quintic = analyze_tracking(
    find_latest_csv(
        "single_joint_quintic_tracking_*.csv",
        "quintic_tracking.csv"
    )
)


print("位移、时长或采样周期不同时，误差不能直接用于判断插值算法优劣。")

# 输出对比表格
print(
    f"{'Metric':<16}"
    f"{'Linear':>12}"
    f"{'Cubic':>12}"
    f"{'Quintic':>12}"
)

print("-" * 52)

for key in linear:
    print(
        f"{key:<16}"
        f"{linear[key]:>12.6f}"
        f"{cubic[key]:>12.6f}"
        f"{quintic[key]:>12.6f}"
    )
