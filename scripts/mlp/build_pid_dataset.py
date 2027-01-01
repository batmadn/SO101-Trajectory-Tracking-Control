"""SO101 PID 残余误差 MLP 离线数据集（不连接机械臂）。

运行： python scripts/mlp/build_pid_dataset.py
可选： python scripts/mlp/build_pid_dataset.py --root /path/to/robot_arm_project
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

JOINTS = ["shoulder_pan.pos", "wrist_roll.pos"]
TASK_ID = "two_joint_fixed_25_0_to_30_3_v2"
TASKS = {3.0: TASK_ID, 4.0: TASK_ID + "_T4", 5.0: TASK_ID + "_T5"}
CONDITIONS = "empty_load_pose_A"
PREFIX = ["pan", "roll"]

# A 仅使用下一拍已知的规划状态；B 增加当前反馈与当前误差。
FEATURES_A = [
    f"{p}_{name}_next"
    for p in PREFIX for name in ("target", "velocity", "acceleration")
]
FEATURES_B = [
    f"{p}_{name}"
    for p in PREFIX
    for name in ("target_next", "velocity_next", "acceleration_next",
                 "actual_now", "error_now")
]
LABELS = [f"{p}_error_next" for p in PREFIX]


def find_pid_runs(root):
    """按运动时间筛选15次完整 PID，保持相同任务几何和参考姿态。"""
    groups = {T: [] for T in TASKS}
    for path in sorted((root / "data/pid/metadata").glob("*/metadata.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        T = meta.get("duration")
        if (T not in TASKS or meta.get("task_id") != TASKS[T]
                or meta.get("conditions") != CONDITIONS
                or meta.get("control") != "pid"
                or meta.get("notes") != "pid_residual_mlp"
                or not str(meta.get("run_id", "")).startswith("pid_run_20270101_")
                or meta.get("status") != "completed"
                or meta.get("protocol") != "quintic_fixed_read_before_send_v2"):
            continue

        run_id = meta["run_id"]
        dt = meta["period"]
        expected_rows = (round((T + meta["hold"]) / dt) + 1) * len(JOINTS)
        if (meta["joints"] != JOINTS
                or meta["unit"] != "degree"
                or not np.isclose(dt, 0.05)
                or not np.isclose(meta["hold"], 2.0)
                or meta["expected_rows"] != expected_rows
                or meta["actual_rows"] != expected_rows
                or [meta[k] for k in ("Kp", "Ki", "Kd")] != [0.8, 0.1, 0.05]):
            raise ValueError(f"实验元数据不符合实验口径：{run_id}")
        csv_path = root / "data/pid/csv" / f"{run_id}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        groups[T].append((run_id, csv_path, meta, path))

    for T, runs in groups.items():
        if len(runs) != 5:
            raise ValueError(f"{T:g}s 应有5次完整实验，实际找到 {len(runs)} 次")

    refs = {json.dumps(meta["reference_pose"], sort_keys=True)
            for runs in groups.values() for _, _, meta, _ in runs}
    if len(refs) != 1:
        raise ValueError("非运动关节参考姿态不一致")
    return groups


def build_one_run(csv_path, meta):
    """单次运行：长表 -> 宽表 -> 下一拍特征和标签。返回 N-1 行。"""
    T = meta["duration"]
    dt = meta["period"]
    N = round(T / dt) + 1
    df = pd.read_csv(csv_path)
    required = ["planned_time", "actual_time", "joint", "phase", "target",
                "actual", "error", "target_velocity", "target_acceleration", "pid_u", "sent"]
    if not set(required).issubset(df.columns) or len(df) != meta["expected_rows"]:
        raise ValueError(f"CSV 字段或行数异常：{csv_path}")
    motion = df.loc[df["phase"] == "motion"].copy()
    if len(motion) != N * len(JOINTS) or set(motion["joint"]) != set(JOINTS):
        raise ValueError(f"运动阶段行数或关节不正确：{csv_path}")
    numeric = [c for c in required if c not in ("joint", "phase")]
    if not np.isfinite(motion[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"运动阶段含缺失或非有限数值：{csv_path}")
    if not np.allclose(motion["error"], motion["target"] - motion["actual"], atol=1e-8):
        raise ValueError(f"error 与 target - actual 不一致：{csv_path}")
    # PID 输出是已执行控制的一部分，不作为本模型预测标签。
    if not np.allclose(df["sent"], df["target"] + df["pid_u"], atol=1e-8):
        raise ValueError(f"下发位置与 PID 补偿记录不一致：{csv_path}")
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"含非有限数值：{csv_path}")

    # 使用 pivot 按计划时间对齐两个关节。重复的时间-关节键会直接报错。
    def wide(column):
        result = motion.pivot(index="planned_time", columns="joint", values=column)
        return result.sort_index().reindex(columns=JOINTS)

    target = wide("target")
    velocity = wide("target_velocity")
    acceleration = wide("target_acceleration")
    actual = wide("actual")
    error = wide("error")
    time = target.index.to_numpy(dtype=float)
    if target.shape != (N, len(JOINTS)) or not np.allclose(time, np.linspace(0, T, N), atol=1e-8):
        raise ValueError(f"计划采样时刻异常：{csv_path}")
    if any(x.isna().any().any() for x in (target, velocity, acceleration, actual, error)):
        raise ValueError(f"某时刻缺少关节记录：{csv_path}")
    if not np.allclose(target.iloc[0], [25, 0], atol=1e-8) or not np.allclose(target.iloc[-1], [30, 3], atol=1e-8):
        raise ValueError(f"规划起终点异常：{csv_path}")

    # 当前时刻 k 的反馈 + 下一拍 k+1 已知的规划状态。
    # 真实下一拍误差只作为标签，不能进入 X。
    samples = pd.DataFrame(index=target.index)
    samples["time_next"] = pd.Series(time, index=target.index).shift(-1)
    for joint, p in zip(JOINTS, PREFIX):
        samples[f"{p}_target_next"] = target[joint].shift(-1)
        samples[f"{p}_velocity_next"] = velocity[joint].shift(-1)
        samples[f"{p}_acceleration_next"] = acceleration[joint].shift(-1)
        samples[f"{p}_actual_now"] = actual[joint]
        samples[f"{p}_error_now"] = error[joint]
        samples[f"{p}_error_next"] = error[joint].shift(-1)

    # 只有最后一行缺少下一拍标签。同步删除，保证输入与标签对应。
    samples = samples.dropna().reset_index().rename(columns={"planned_time": "time_now"})
    if len(samples) != N - 1:
        raise ValueError(f"下一拍样本数异常：{csv_path}")
    samples.insert(0, "run_id", meta["run_id"])
    samples.insert(1, "duration_s", T)  # 仅用于标记工况，不作为网络特征
    return samples[["run_id", "duration_s", "time_now", "time_next", *FEATURES_B, *LABELS]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.root.resolve()
    runs_by_duration = find_pid_runs(root)
    # 先处理完整运行，避免跨实验 shift。
    parts = {
        T: [(rid, build_one_run(path, meta)) for rid, path, meta, _ in runs]
        for T, runs in runs_by_duration.items()
    }
    # 3s / 5s 各取前4次训练、最后1次验证；4s全部作为留出测试。
    groups = {
        "train": parts[3.0][:4] + parts[5.0][:4],
        "val": parts[3.0][4:] + parts[5.0][4:],
        "test": parts[4.0],
    }
    runs = [r for records in runs_by_duration.values() for r in records]
    out = root / "experiments/organized_20261230/06_mlp/dataset" / (
        "pid_residual_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "PID residual error; held-out 4 s evaluation at fixed pose and endpoints",
        "task_ids": TASKS,
        "development_durations_s": [3, 5], "held_out_duration_s": [4],
        "split_policy": "sort whole runs by run_id; 3s/5s first 4 train, last 1 val; all 4s test", "conditions": CONDITIONS, "joints": JOINTS,
        "sample_period_s": 0.05, "label": "error(k+1) = target(k+1) - actual(k+1)",
        "features_A": FEATURES_A, "features_B": FEATURES_B, "labels": LABELS,
        "standardization": "not applied; finetune.py reuses original Model B input standardization",
        "control": "pid", "pid_gains": [0.8, 0.1, 0.05],
        "note_filter": "pid_residual_mlp",
        "splits": {},
        "sources": [{"run_id": rid, "csv": str(path.relative_to(root)),
                     "metadata": str(mp.relative_to(root))}
                    for rid, path, _, mp in runs],
    }
    for split, records in groups.items():
        table = pd.concat([frame for _, frame in records], ignore_index=True)
        table.to_csv(out / f"{split}.csv", index=False)
        manifest["splits"][split] = {
            "runs": [rid for rid, _ in records], "samples": len(table),
            "durations_s": sorted(table["duration_s"].unique().tolist())}
        print(f"{split}: {len(records)} runs, {len(table)} samples, "
              f"X_A={table[FEATURES_A].shape}, X_B={table[FEATURES_B].shape}, "
              f"Y={table[LABELS].shape}")
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"数据集已保存：{out}")
    print("仅用于离线流程验证，没有训练模型或连接机械臂。")


if __name__ == "__main__":
    main()
