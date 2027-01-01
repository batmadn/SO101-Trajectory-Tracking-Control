"""SO101：PID + 残余误差 MLP 联合控制。默认离线回放，--live 才连接硬件。"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from online_prediction import ROOT, CONDITIONS, JOINTS, FEATURES, LABELS, make_features
from mlp_compensation import CAP, RAMP, ERROR_STOP, compensation, load_task, metrics

sys.path.insert(0, str(ROOT / "scripts/mult"))
from experiment import (
    IncrementalPID, calculate_coefficients, quintic_interpolation,
    read_pose, joint_vector, wait_until, send_position,
    move_to_start, check_reference,
)

MLP_DIR = ROOT / "experiments/organized_20261230/06_mlp"
GAINS = {"Kp": 0.8, "Ki": 0.1, "Kd": 0.05}
MODEL_KIND = "finetuned"   # 根据 3s/5s 验证集选择，而不是根据4s测试集选择
FIELDS = [
    "planned_time", "actual_time", "joint", "target",
    "pid_u", "mlp_u", "total_u", "command", "sent",
    "actual", "error", "target_velocity", "target_acceleration",
    "phase", "predicted_error_next", "inference_ms", "command_time",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_training(training):
    if training is None:
        folders = sorted((MLP_DIR / "training").glob("pid_residual_*_transfer_*"))
        training = next((p for p in reversed(folders)
                         if (p / "training_manifest.json").is_file()), None)
        if training is None:
            raise FileNotFoundError("未找到 PID 残余误差训练结果")
    training = training.resolve()
    manifest = json.loads((training / "training_manifest.json").read_text())
    model_path = training / MODEL_KIND / "best_model.pth"
    dataset = Path(manifest["dataset_dir"])
    dataset_manifest = dataset / "manifest.json"
    if sha256(dataset_manifest) != manifest["dataset_manifest_sha256"]:
        raise ValueError("训练所用数据集 manifest 与当前记录不一致")
    metadata = json.loads(dataset_manifest.read_text())
    if metadata["control"] != "pid" or metadata["pid_gains"] != list(GAINS.values()):
        raise ValueError("数据集不是本轮固定 PID 控制条件")
    return training, model_path, dataset, metadata


def load_pid_predictor(model_path, dataset):
    import torch
    from model import ErrorMLP

    torch.set_num_threads(1)
    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    if (list(ck["features"]) != FEATURES or list(ck["labels"]) != LABELS
            or list(ck["architecture"]) != [10, 32, 32, 2]
            or ck.get("training_mode") != MODEL_KIND
            or Path(ck["dataset_dir"]).resolve() != dataset.resolve()):
        raise ValueError("模型结构、特征或训练来源不符合本轮任务")
    net = ErrorMLP(10, 2)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    mean, scale = ck["input_mean"], ck["input_scale"]

    def predict(X):
        with torch.no_grad():
            return net((torch.tensor(X, dtype=torch.float32)-mean)/scale).numpy()

    predict(np.zeros((1, 10)))  # 预热
    print("部署模型:", model_path)
    print("最佳验证 RMSE:", ck["best_val_loss"] ** .5)
    return predict


def make_plan(task):
    T, dt = task["duration"], task["period"]
    coeff = calculate_coefficients(np.array(task["start"]), np.array(task["goal"]), T)
    return [quintic_interpolation(coeff, min(k*dt, T))
            for k in range(round((T+task["hold"])/dt)+1)]


def make_pids():
    return [IncrementalPID(GAINS["Kp"], GAINS["Ki"], GAINS["Kd"]) for _ in JOINTS]


def control_step(pids, plan, actual, k, task, predict, alpha):
    """核心控制一步：当前反馈 -> PID -> 下一拍误差预测 -> 位置指令。"""
    target, _, _ = plan[k]
    error = target - actual

    pid_u = np.array([pid.update(p, a)
                      for pid, p, a in zip(pids, target, actual)])
    prediction = np.full(len(JOINTS), np.nan)
    mlp_u = np.zeros(len(JOINTS))
    inference_ms = np.nan

    # PID 始终工作。MLP 仅作用于运动阶段，开始与结束使用原渐变权重。
    T, dt = task["duration"], task["period"]
    if k < round(T/dt):
        X = make_features(*plan[k+1], actual, error)
        tick = time.perf_counter()
        prediction = predict(X)[0]
        inference_ms = (time.perf_counter()-tick)*1000
        mlp_u = compensation(prediction, alpha, k*dt, T)

    total_u = pid_u + mlp_u
    command = target + total_u
    return error, pid_u, mlp_u, total_u, command, prediction, inference_ms


def preview(task, predict, dataset_meta, alpha):
    """使用已记录 PID 反馈回放，不能替代加入补偿后的真实闭环响应。"""
    plan = make_plan(task)
    dt = task["period"]
    max_mlp = np.zeros(2)
    max_total = np.zeros(2)
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    timing = []
    runs = dataset_meta["splits"]["test"]["runs"]
    for run_id in runs:
        meta = json.loads((ROOT / "data/pid/metadata" / run_id / "metadata.json").read_text())
        if (meta["status"] != "completed" or meta["task_config"] != task
                or meta["conditions"] != CONDITIONS
                or any(meta[key] != value for key, value in GAINS.items())):
            raise ValueError(f"PID 回放任务不一致: {run_id}")
        df = pd.read_csv(ROOT / "data/pid/csv" / f"{run_id}.csv")
        actual = df.pivot(index="planned_time", columns="joint", values="actual").sort_index()
        actual = actual[JOINTS]
        recorded = df.pivot(index="planned_time", columns="joint", values="pid_u").sort_index()[JOINTS]
        if (len(actual) != len(plan) or not np.allclose(actual.index, np.arange(len(plan))*dt)):
            raise ValueError(f"回放数据时刻不一致: {run_id}")

        pids = make_pids()
        for k, values in enumerate(actual.to_numpy()):
            e, pid_u, mlp_u, total, cmd, pred, ms = control_step(
                pids, plan, values, k, task, predict, alpha)
            if not np.allclose(pid_u, recorded.iloc[k].to_numpy(), atol=1e-8):
                raise RuntimeError(f"PID 回放结果与原控制量不一致: {run_id}, k={k}")
            if (not np.isfinite(cmd).all()
                    or np.any(abs(total) > task["max_compensation"])
                    or np.any(cmd < task["command_min"]) or np.any(cmd > task["command_max"])):
                raise RuntimeError(f"候选联合补偿超出原实验范围: {run_id}, k={k}")
            max_mlp = np.maximum(max_mlp, abs(mlp_u))
            max_total = np.maximum(max_total, abs(total))
            low, high = np.minimum(low, cmd), np.maximum(high, cmd)
            if np.isfinite(ms):
                timing.append(ms)

    print("alpha:", alpha, "回放实验数:", len(runs))
    print("PID 回放与原始补偿一致")
    print("MLP 最大绝对补偿:", max_mlp)
    print("总最大绝对补偿:", max_total)
    print("候选指令最小/最大:", low, high)
    print(f"单步推理平均/最大: {np.mean(timing):.3f} / {np.max(timing):.3f} ms")
    print("离线回放结束，未连接机械臂；不是联合补偿后的真实跟踪效果。")


def capture(robot, task, reference, predict, out, alpha, model_path, training):
    plan = make_plan(task)
    T, dt = task["duration"], task["period"]
    motion_steps = round(T/dt)
    pids = make_pids()
    action = read_pose(robot)
    check_reference(action, reference, task)
    rows = []
    meta = {
        "status": "running", "mode": "pid_mlp_compensation",
        "alpha": alpha, **GAINS, "model_kind": MODEL_KIND,
        "model": str(model_path), "model_sha256": sha256(model_path),
        "training_dir": str(training),
        "mlp_cap_deg": CAP, "ramp_s": RAMP,
        "total_compensation_cap_deg": task["max_compensation"],
        "task": task, "conditions": CONDITIONS, "reference_pose": reference,
        "protocol": "quintic_pid_read_predict_send_v1",
        "expected_rows": len(plan)*len(JOINTS),
        "initial": None,
    }
    try:
        initial = move_to_start(robot, task, action)
        meta["initial"] = initial
        check_reference(initial, reference, task)
        (out/"metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        start = time.perf_counter()
        for k, (target, velocity, acceleration) in enumerate(plan):
            t = k*dt
            wait_until(start+t)
            actual = joint_vector(read_pose(robot), JOINTS)
            actual_time = time.perf_counter()-start
            error = target-actual
            if not np.isfinite(error).all() or np.any(abs(error) > ERROR_STOP):
                raise RuntimeError(f"跟踪异常，中止本次实验: {error}")

            error, pid_u, mlp_u, total, cmd, pred, ms = control_step(
                pids, plan, actual, k, task, predict, alpha)
            if time.perf_counter() >= start+t+dt:
                raise RuntimeError("本拍计算超出采样周期，中止")
            # 原有统一出口检查总补偿与位置边界，不改变 PID 本身。
            sent = send_position(robot, action, JOINTS, cmd, task, total)
            command_time = time.perf_counter()-start
            for j, name in enumerate(JOINTS):
                rows.append([
                    t, actual_time, name, target[j], pid_u[j], mlp_u[j],
                    total[j], cmd[j], sent[name], actual[j], error[j],
                    velocity[j], acceleration[j], "motion" if k <= motion_steps else "hold",
                    pred[j], ms, command_time,
                ])
        meta["status"] = "completed"
    except BaseException as exc:
        meta["status"] = "aborted"
        meta["abort_reason"] = str(exc) or type(exc).__name__
        raise
    finally:
        meta["actual_rows"] = len(rows)
        pd.DataFrame(rows, columns=FIELDS).to_csv(out/"tracking_raw.csv", index=False)
        (out/"metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        print("实验数据目录:", out)
    return pd.DataFrame(rows, columns=FIELDS)


def report(df, out, alpha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = metrics(df)
    for name in JOINTS:
        g = df[df.joint == name].sort_values("planned_time")
        motion = g[g.phase == "motion"]
        for field in ("pid_u", "mlp_u", "total_u"):
            result.loc[name, "max_" + field] = g[field].abs().max()
        # 第 k 拍预测必须与第 k+1 拍实测误差计算残差。
        pred = motion.predicted_error_next.to_numpy()[:-1]
        true_next = motion.error.to_numpy()[1:]
        result.loc[name, "prediction_RMSE"] = np.sqrt(np.mean((true_next-pred)**2))
    result.to_csv(out/"metrics.csv")
    print("========== 联合控制运动阶段跟踪误差 ==========")
    print(result.to_string())
    print("Overall tracking RMSE:", np.sqrt(np.mean(result.RMSE.to_numpy()**2)))
    g = df[df.joint == JOINTS[0]].sort_values("planned_time")
    print(f"推理平均/最大: {g.inference_ms.mean():.3f} / {g.inference_ms.max():.3f} ms")
    intervals = g.actual_time.diff().dropna()*1000
    print(f"反馈间隔平均/最大: {intervals.mean():.3f} / {intervals.max():.3f} ms")
    print("超过下拍时限的下发次数:", int((g.command_time > g.planned_time+0.05).sum()))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i, joint in enumerate(JOINTS):
        g = df[df.joint == joint]
        t = g.planned_time
        axes[i, 0].plot(t, g.target, "--", label="Target")
        axes[i, 0].plot(t, g.actual, label="Actual")
        axes[i, 1].plot(t, g.error, label="Tracking error")
        axes[i, 1].axhline(0, color="black", linewidth=.7)
        for f in ("pid_u", "mlp_u", "total_u"):
            axes[i, 2].plot(t, g[f], label=f)
        for ax, title in zip(axes[i], ("Tracking", "Error", "Compensation")):
            ax.set(title=f"{joint} {title}", xlabel="Time (s)", ylabel="deg")
            ax.axvline(4, color="gray", linestyle=":")
            ax.legend(fontsize=8)
            ax.grid(alpha=.3)
    fig.suptitle(f"PID + MLP, alpha={alpha}")
    fig.tight_layout()
    fig.savefig(out/"tracking.png", dpi=240)
    plt.close(fig)


def live(task, predict, alpha, model_path, training):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    # 原 PID 任务已验证的总补偿范围，不扩大现有指令区间。
    cap = task["max_compensation"]
    low = np.minimum(task["start"], task["goal"])-cap
    high = np.maximum(task["start"], task["goal"])+cap
    if np.any(low < task["command_min"]) or np.any(high > task["command_max"]):
        raise RuntimeError("总补偿包络超出原实验范围")
    key = hashlib.sha256(json.dumps([task["task_id"], CONDITIONS],
                                    ensure_ascii=False).encode()).hexdigest()[:16]
    reference = json.loads((ROOT/"data/references"/f"{key}.json").read_text())
    robot = SO101Follower(SO101FollowerConfig(
        port="/dev/so101_follower", id="so101_follower_v2", use_degrees=True))
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("请检查校准状态")
        pose = read_pose(robot)
        check_reference(pose, reference, task)
        q = joint_vector(pose, JOINTS)
        if np.any(q < task["command_min"]) or np.any(q > task["command_max"]):
            raise RuntimeError("当前姿态不在原复位范围内")
        print("当前姿态:", pose)
        print("任务:", task["start"], "->", task["goal"], "alpha:", alpha)
        print("PID:", GAINS, "MLP cap:", CAP, "总补偿上限:", cap)
        print("可能运动指令包络:", low, high)
        if input("确认复位和运动空间后输入 y：").strip().lower() != "y":
            return
        out = MLP_DIR/"deployment"/f"pid_mlp_{datetime.now():%Y%m%d_%H%M%S_%f}"
        out.mkdir(parents=True, exist_ok=False)
        df = capture(robot, task, reference, predict, out, alpha, model_path, training)
    finally:
        if robot.is_connected:
            robot.disconnect()
    report(df, out, alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=.25)
    parser.add_argument("--training", type=Path, default=None)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("alpha 需在0到1之间")
    task = load_task()
    training, model_path, dataset, dataset_meta = get_training(args.training)
    predict = load_pid_predictor(model_path, dataset)
    preview(task, predict, dataset_meta, args.alpha)
    if args.live:
        live(task, predict, args.alpha, model_path, training)


if __name__ == "__main__":
    main()
