"""SO101 双关节 MLP 离线数据集（固定轨迹 pilot，不连接机械臂）。

运行： python scripts/mlp/build_dataset.py
可选： python scripts/mlp/build_dataset.py --root /path/to/robot_arm_project
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

JOINTS = ["shoulder_pan.pos", "wrist_roll.pos"]
TASK_ID = "two_joint_fixed_25_0_to_30_3_v2"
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


def find_baseline_runs(root):
    """查找此次固定任务的 5 份 Baseline 数据，排除其他姿态和中止实验。"""
    paths = []
    for path in sorted((root / "data/baseline/metadata").glob("*/metadata.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta.get("task_id") != TASK_ID
                or meta.get("conditions") != CONDITIONS
                or meta.get("control") != "baseline"
                or meta.get("status") != "completed"
                or meta.get("protocol") != "quintic_fixed_read_before_send_v2"):
            continue
        run_id = meta["run_id"]
        if (meta["joints"] != JOINTS
                or meta["unit"] != "degree"
                or not np.isclose(meta["period"], 0.05)
                or not np.isclose(meta["duration"], 3.0)
                or not np.isclose(meta["hold"], 2.0)
                or meta["expected_rows"] != 202
                or meta["actual_rows"] != 202
                or [meta[k] for k in ("Kp", "Ki", "Kd")] != [0, 0, 0]):
            raise ValueError(f"实验元数据不符合 pilot 口径：{run_id}")
        csv_path = root / "data/baseline/csv" / f"{run_id}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        paths.append((run_id, csv_path, meta, path))
    if len(paths) != 5:
        raise ValueError(f"本次 pilot 固定使用5次 Baseline，实际找到 {len(paths)} 次")
    refs = {json.dumps(meta["reference_pose"], sort_keys=True) for _, _, meta, _ in paths}
    if len(refs) != 1:
        raise ValueError("非运动关节参考姿态不一致，先检查实验条件")
    return paths


def build_one_run(csv_path, meta):
    """单次运行：长表 -> 宽表 -> 下一拍特征和标签。返回60行。"""
    df = pd.read_csv(csv_path)
    required = ["planned_time", "actual_time", "joint", "phase", "target",
                "actual", "error", "target_velocity", "target_acceleration", "pid_u", "sent"]
    if not set(required).issubset(df.columns) or len(df) != meta["expected_rows"]:
        raise ValueError(f"CSV 字段或行数异常：{csv_path}")
    motion = df.loc[df["phase"] == "motion"].copy()
    if len(motion) != 122 or set(motion["joint"]) != set(JOINTS):
        raise ValueError(f"运动阶段行数或关节不正确：{csv_path}")
    numeric = [c for c in required if c not in ("joint", "phase")]
    if not np.isfinite(motion[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"运动阶段含缺失或非有限数值：{csv_path}")
    if not np.allclose(motion["error"], motion["target"] - motion["actual"], atol=1e-8):
        raise ValueError(f"error 与 target - actual 不一致：{csv_path}")
    if not np.allclose(motion["pid_u"], 0, atol=1e-8):
        raise ValueError(f"Baseline 不应含外环补偿：{csv_path}")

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
    if target.shape != (61, 2) or not np.allclose(time, np.linspace(0, 3, 61), atol=1e-8):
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
    if len(samples) != 60:
        raise ValueError(f"下一拍样本数异常：{csv_path}")
    samples.insert(0, "run_id", meta["run_id"])
    return samples[["run_id", "time_now", "time_next", *FEATURES_B, *LABELS]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.root.resolve()
    runs = find_baseline_runs(root)
    # 按完整运行划分，先处理每次实验，再 concat；不跨运行 shift。
    parts = [(rid, build_one_run(path, meta)) for rid, path, meta, _ in runs]
    groups = {"train": parts[:3], "val": parts[3:4], "test": parts[4:]}
    out = root / "experiments/organized_20261230/06_mlp/dataset" / (
        "pilot_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "fixed-trajectory pipeline validation only; not generalization evidence",
        "task_id": TASK_ID, "conditions": CONDITIONS, "joints": JOINTS,
        "sample_period_s": 0.05, "label": "error(k+1) = target(k+1) - actual(k+1)",
        "features_A": FEATURES_A, "features_B": FEATURES_B, "labels": LABELS,
        "standardization": "not applied; fit on train only in train.py",
        "splits": {},
        "sources": [{"run_id": rid, "csv": str(path.relative_to(root)),
                     "metadata": str(mp.relative_to(root))}
                    for rid, path, _, mp in runs],
    }
    for split, records in groups.items():
        table = pd.concat([frame for _, frame in records], ignore_index=True)
        table.to_csv(out / f"{split}.csv", index=False)
        manifest["splits"][split] = {
            "runs": [rid for rid, _ in records], "samples": len(table)}
        print(f"{split}: {len(records)} runs, {len(table)} samples, "
              f"X_A={table[FEATURES_A].shape}, X_B={table[FEATURES_B].shape}, "
              f"Y={table[LABELS].shape}")
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"数据集已保存：{out}")
    print("仅用于离线流程验证，没有训练模型或连接机械臂。")


if __name__ == "__main__":
    main()
