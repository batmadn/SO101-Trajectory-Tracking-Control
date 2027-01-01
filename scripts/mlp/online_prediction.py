"""SO101 Model B: first replay offline, then run online shadow prediction.
The MLP never changes the Baseline position command.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / (
    "experiments/organized_20261230/06_mlp/dataset/"
    "multi_duration_20261231_122346_656499"
)
MODEL_PATH = DATA_DIR.parent.parent / "training" / (
    "multi_duration_20261231_122346_656499_model_B_20261231_122636_329422/"
    "best_model.pth"
)
TASK_PATH = ROOT / "config/task_T4.json"
CONDITIONS = "empty_load_pose_A"
JOINTS = ["shoulder_pan.pos", "wrist_roll.pos"]
PREFIXES = ["pan", "roll"]
FEATURES = [
    f"{prefix}_{field}"
    for prefix in PREFIXES
    for field in ("target_next", "velocity_next", "acceleration_next",
                  "actual_now", "error_now")
]
LABELS = ["pan_error_next", "roll_error_next"]


def make_features(q_next, v_next, a_next, q_actual, error):
    # 每一行对应一个关节，展开顺序与训练集完全相同。
    return np.column_stack(
        (q_next, v_next, a_next, q_actual, error)
    ).reshape(1, 10)


def load_predictor():
    import torch
    from model import ErrorMLP

    torch.set_num_threads(1)
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if ckpt["features"] != FEATURES or ckpt["labels"] != LABELS:
        raise ValueError("模型特征或输出顺序与本程序不一致")

    net = ErrorMLP(10, 2)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    mean, scale = ckpt["input_mean"], ckpt["input_scale"]

    def predict(X):
        X = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            y = net((X - mean) / scale)
        return y.numpy()

    # 预热模型，避免首次推理的额外开销影响真机周期。
    predict(np.zeros((1, 10)))
    return predict


def replay(predict):
    """只使用一条已归档的4秒测试轨迹检查单步推理，不连接机器人。"""
    df = pd.read_csv(DATA_DIR / "test.csv")
    group = df[df["run_id"] == df["run_id"].iloc[0]]
    batch = group[FEATURES].to_numpy()
    expected = predict(batch)
    result, costs = [], []
    for row in batch:
        start = time.perf_counter()
        result.append(predict(row.reshape(1, 10))[0])
        costs.append((time.perf_counter() - start) * 1000)

    print("离线回放样本数：", len(group))
    print("逐拍推理与批量推理最大差值：",
          np.max(np.abs(np.asarray(result) - expected)))
    print(f"平均单步推理：{np.mean(costs):.3f} ms")
    print(f"最大单步推理：{np.max(costs):.3f} ms")
    print("离线回放结束，未连接机械臂。")


def capture(robot, task, reference, predict, helpers, out):
    calculate_coefficients, quintic_interpolation, read_pose, joint_vector, \
        wait_until, send_position, move_to_start, check_reference = helpers

    q0 = np.array(task["start"], dtype=float)
    qf = np.array(task["goal"], dtype=float)
    T, dt = task["duration"], task["period"]
    motion_steps = round(T / dt)
    total_steps = motion_steps + round(task["hold"] / dt)

    # 保留原实验的复位及参考姿态检查，不改变实验边界。
    action = read_pose(robot)
    check_reference(action, reference, task)
    initial = move_to_start(robot, task, action)
    check_reference(initial, reference, task)

    coeff = calculate_coefficients(q0, qf, T)
    plan = [quintic_interpolation(coeff, min(i * dt, T))
            for i in range(total_steps + 1)]

    rows, raw = [], []
    previous = None
    status = "completed"
    start = time.perf_counter()

    try:
        for k, (target, velocity, acceleration) in enumerate(plan):
            t = k * dt
            wait_until(start + t)

            actual = joint_vector(read_pose(robot), JOINTS)
            actual_time = time.perf_counter() - start
            error = target - actual

            # 先下发与原 Baseline 完全相同的指令。
            # MLP 推理放在下发之后，不把预测量加到指令中。
            sent = send_position(robot, action, JOINTS, target, task)
            command_time = time.perf_counter() - start

            for j, joint in enumerate(JOINTS):
                raw.append([
                    t, actual_time, joint, target[j], 0.0, sent[joint],
                    actual[j], error[j], velocity[j], acceleration[j],
                    "motion" if k <= motion_steps else "hold"
                ])

            # 当前真实误差匹配上一拍预测，而不是当前拍预测。
            if previous is not None:
                previous["actual_time_next"] = actual_time
                for j, prefix in enumerate(PREFIXES):
                    previous[f"{prefix}_error_next"] = error[j]
                    previous[f"{prefix}_residual"] = (
                        error[j] - previous[f"{prefix}_prediction"]
                    )
                rows.append(previous)
                previous = None

            # 最后一拍及保持阶段不再预测，避免超出训练时间范围。
            if k < motion_steps:
                q_next, v_next, a_next = plan[k + 1]
                X = make_features(q_next, v_next, a_next, actual, error)

                inference_start = time.perf_counter()
                prediction = predict(X)[0]
                ready_time = time.perf_counter() - start
                inference_ms = (time.perf_counter() - inference_start) * 1000

                previous = dict(zip(FEATURES, X[0]))
                previous.update({
                    "time_now": t,
                    "time_next": (k + 1) * dt,
                    "actual_time_now": actual_time,
                    "command_time": command_time,
                    "prediction_ready_time": ready_time,
                    "inference_ms": inference_ms,
                    "deadline_missed": ready_time > (k + 1) * dt,
                })

                for j, prefix in enumerate(PREFIXES):
                    previous[f"{prefix}_prediction"] = prediction[j]
                    previous[f"{prefix}_persistence"] = error[j]
                    previous[f"{prefix}_constant"] = q_next[j] - actual[j]

    except BaseException:
        status = "aborted"
        raise
    finally:
        pd.DataFrame(rows).to_csv(out / "online_predictions.csv", index=False)
        pd.DataFrame(raw, columns=[
            "planned_time", "actual_time", "joint", "target", "pid_u",
            "sent", "actual", "error", "target_velocity",
            "target_acceleration", "phase"
        ]).to_csv(out / "baseline_raw.csv", index=False)

        meta = {
            "status": status, "mode": "shadow_baseline",
            "model": str(MODEL_PATH), "task": task, "conditions": CONDITIONS,
            "reference_pose": reference, "initial": initial,
            "expected_predictions": motion_steps,
            "actual_predictions": len(rows)
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        print("数据目录：", out)

    return pd.DataFrame(rows)


def report(df, out):
    import matplotlib.pyplot as plt

    true = df[LABELS].to_numpy()
    metrics = []
    for name, suffix in [("Persistence", "persistence"),
                         ("Constant Position", "constant"),
                         ("Model B", "prediction")]:
        pred = df[[f"{p}_{suffix}" for p in PREFIXES]].to_numpy()
        e = true - pred
        mae = np.mean(np.abs(e), axis=0)
        rmse = np.sqrt(np.mean(e**2, axis=0))
        print(f"{name}: MAE={mae}, RMSE={rmse}, "
              f"Overall RMSE={np.sqrt(np.mean(e**2)):.6f}")
        for j, joint in enumerate(JOINTS):
            metrics.append([name, joint, mae[j], rmse[j], np.max(np.abs(e[:, j]))])

    pd.DataFrame(metrics, columns=["method", "joint", "MAE", "RMSE", "max_error"]
                 ).to_csv(out / "metrics.csv", index=False)

    print(f"平均推理时间：{df['inference_ms'].mean():.3f} ms")
    print(f"最大推理时间：{df['inference_ms'].max():.3f} ms")
    print("预测晚于下一计划时刻的次数：", int(df["deadline_missed"].sum()))
    intervals = df["actual_time_next"] - df["actual_time_now"]
    print(f"实际反馈间隔平均/最大：{intervals.mean()*1000:.3f} / "
          f"{intervals.max()*1000:.3f} ms")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    t = df["time_next"]
    for j, p in enumerate(PREFIXES):
        ax = axes[j, 0]
        ax.plot(t, true[:, j], color="black", label="True error")
        ax.plot(t, df[f"{p}_prediction"], label="Model B")
        ax.plot(t, df[f"{p}_persistence"], linestyle="--", label="Persistence")
        ax.set_title(JOINTS[j] + " prediction")
        ax.set_ylabel("Tracking error (deg)")
        ax.legend()
        ax = axes[j, 1]
        ax.plot(t, df[f"{p}_residual"], label="Model B residual")
        ax.axhline(0, color="black", linestyle="--")
        ax.set_title(JOINTS[j] + " residual")
        ax.set_ylabel("Prediction error (deg)")
        ax.legend()
        for panel in axes[j]:
            panel.set_xlabel("Time (s)")
            panel.grid()
    fig.tight_layout()
    fig.savefig(out / "online_prediction.png", dpi=300)
    plt.close(fig)


def live(predict):
    sys.path.insert(0, str(ROOT / "scripts/mult"))
    from experiment import (
        calculate_coefficients, quintic_interpolation, read_pose, joint_vector,
        wait_until, send_position, move_to_start, check_reference
    )
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    helpers = (
        calculate_coefficients, quintic_interpolation, read_pose, joint_vector,
        wait_until, send_position, move_to_start, check_reference
    )
    task = json.loads(TASK_PATH.read_text())
    if (task["joints"] != JOINTS or task["duration"] != 4.0
            or task["period"] != 0.05 or task["start"] != [25.0, 0.0]
            or task["goal"] != [30.0, 3.0]):
        raise ValueError("任务配置与本轮4秒实验不一致")
    key = hashlib.sha256(json.dumps(
        [task["task_id"], CONDITIONS], ensure_ascii=False
    ).encode()).hexdigest()[:16]
    reference = json.loads((ROOT / "data/references" / f"{key}.json").read_text())

    config = SO101FollowerConfig(port="/dev/so101_follower",
                                 id="so101_follower_v2", use_degrees=True)
    robot = SO101Follower(config)
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated or not config.use_degrees:
            raise RuntimeError("请检查角度模式和校准")
        pose = read_pose(robot)
        print("当前姿态：", pose)
        print("参考姿态：", reference)
        print("任务：", task["start"], "->", task["goal"])
        print("运行模式：Baseline + MLP 旁路预测，无补偿")
        check_reference(pose, reference, task)
        q = joint_vector(pose, JOINTS)
        if np.any(q < task["command_min"]) or np.any(q > task["command_max"]):
            raise RuntimeError("当前运动关节位置超出原实验复位范围")
        if input("确认复位及运动空间安全后输入 y：").strip().lower() != "y":
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = DATA_DIR.parent.parent / "deployment" / f"shadow_{stamp}"
        out.mkdir(parents=True, exist_ok=False)
        df = capture(robot, task, reference, predict, helpers, out)
    finally:
        if robot.is_connected:
            robot.disconnect()

    if len(df) == round(task["duration"] / task["period"]):
        report(df, out)
    else:
        print("预测样本数不完整，请检查数据，暂不生成正式评价。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true",
                        help="使用真机；默认仅离线回放")
    args = parser.parse_args()
    predictor = load_predictor()
    if args.live:
        live(predictor)
    else:
        replay(predictor)
