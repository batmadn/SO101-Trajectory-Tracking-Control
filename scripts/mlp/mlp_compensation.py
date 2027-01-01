"""SO101: predicted-error compensation pilot. Default: no hardware access.

Place beside online_prediction.py in scripts/mlp/.
The prediction uses the same frozen Model B and feature ordering.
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

from online_prediction import (
    ROOT, DATA_DIR, MODEL_PATH, TASK_PATH, CONDITIONS, JOINTS, PREFIXES,
    FEATURES, LABELS, load_predictor, make_features,
)

SHADOW = DATA_DIR.parent.parent / "deployment/shadow_20270101_115835_385102"
CAP = 0.30            # deg; pilot compensation amplitude, not a joint limit
RAMP = 0.50           # s; smoothly start and end motion compensation
ERROR_STOP = 1.50     # deg; stop pilot on tracking deviation beyond this value

FIELDS = [
    "planned_time", "actual_time", "joint", "target", "mlp_u", "command",
    "sent", "actual", "error", "target_velocity", "target_acceleration",
    "phase", "predicted_error_next", "inference_ms", "command_time",
]


def load_task():
    task = json.loads(TASK_PATH.read_text())
    if (task["joints"] != JOINTS or task["start"] != [25.0, 0.0]
            or task["goal"] != [30.0, 3.0] or task["duration"] != 4.0
            or task["period"] != 0.05 or task["hold"] != 2.0):
        raise ValueError("本脚本仅对应已经验证过的4秒双关节任务")
    # The entire possible command envelope must stay inside the original bounds.
    lo = np.minimum(task["start"], task["goal"]) - CAP
    hi = np.maximum(task["start"], task["goal"]) + CAP
    if (np.any(lo < task["command_min"]) or np.any(hi > task["command_max"])
            or CAP > task["max_compensation"]):
        raise ValueError("补偿后的指令范围超出已有实验边界")
    return task


def compensation(prediction, alpha, t, T):
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != (2,) or not np.isfinite(prediction).all():
        raise ValueError("模型输出无效")
    # Smoothstep weight: 0 at t=0 and t=T, 1 during the central motion.
    s = np.clip(min(t, T - t) / RAMP, 0.0, 1.0)
    weight = s*s*(3-2*s)
    return np.clip(alpha * weight * prediction, -CAP, CAP)


def load_shadow(shadow, task):
    meta = json.loads((shadow / "metadata.json").read_text())
    if (meta["status"] != "completed" or meta["mode"] != "shadow_baseline"
            or meta["task"] != task or meta["conditions"] != CONDITIONS
            or Path(meta["model"]).resolve() != MODEL_PATH.resolve()):
        raise ValueError("旁路记录与当前模型或任务不一致")
    baseline = pd.read_csv(shadow / "baseline_raw.csv")
    expected = round((task["duration"] + task["hold"]) / task["period"]) + 1
    for name in JOINTS:
        g = baseline[baseline["joint"] == name].sort_values("planned_time")
        if (len(g) != expected or not np.allclose(
                g["planned_time"], np.arange(expected) * task["period"])):
            raise ValueError("旁路基准记录不完整")
    return baseline


def preview(predict, task, baseline, shadow, alpha):
    df = pd.read_csv(shadow / "online_predictions.csv").sort_values("time_now")
    T, dt = task["duration"], task["period"]
    step_count = round(T / dt)
    if len(df) != step_count or not np.allclose(
            df["time_now"], np.arange(step_count)*dt):
        raise ValueError("旁路记录的预测时刻不完整")
    predicted = predict(df[FEATURES].to_numpy())
    target = (baseline.pivot(index="planned_time", columns="joint", values="target")
              .reindex(columns=JOINTS).sort_index().to_numpy())
    u = np.zeros_like(target)
    for k in range(step_count):
        u[k] = compensation(predicted[k], alpha, k*dt, T)
    cmd = target + u
    if np.any(cmd < task["command_min"]) or np.any(cmd > task["command_max"]):
        raise ValueError("预览指令超出原有运动范围")
    print("系数 alpha:", alpha, "补偿幅度上限:", CAP, "deg")
    print("每个关节最大绝对补偿:", np.max(np.abs(u), axis=0))
    print("预览指令最小/最大:", cmd.min(axis=0), cmd.max(axis=0))
    print("预览控制点数:", len(cmd))
    print("仅计算历史反馈上的候选指令；不代表真实补偿后的跟踪误差。")
    print("离线预览结束，未连接机械臂。")
    return cmd


def capture(robot, task, reference, predict, helpers, out, alpha, shadow):
    calculate_coefficients, quintic_interpolation, read_pose, joint_vector, \
        wait_until, send_position, move_to_start, check_reference = helpers
    q0, qf = np.array(task["start"]), np.array(task["goal"])
    T, dt = task["duration"], task["period"]
    motion_steps = round(T / dt)
    total_steps = motion_steps + round(task["hold"] / dt)
    coeff = calculate_coefficients(q0, qf, T)
    plan = [quintic_interpolation(coeff, min(k*dt, T))
            for k in range(total_steps + 1)]

    action = read_pose(robot)
    check_reference(action, reference, task)
    initial = move_to_start(robot, task, action)
    check_reference(initial, reference, task)
    rows = []
    meta = {
        "status": "running", "mode": "mlp_compensation",
        "alpha": alpha, "compensation_cap_deg": CAP, "ramp_s": RAMP,
        "pilot_error_stop_deg": ERROR_STOP, "model": str(MODEL_PATH),
        "task": task, "conditions": CONDITIONS, "reference_pose": reference,
        "initial": initial, "baseline_shadow": str(shadow),
        "protocol": "quintic_fixed_read_predict_send_v1",
        "expected_rows": len(plan)*len(JOINTS),
    }
    start = time.perf_counter()
    try:
        for k, (target, velocity, acceleration) in enumerate(plan):
            t = k*dt
            wait_until(start+t)
            pose = read_pose(robot)
            actual = joint_vector(pose, JOINTS)
            actual_time = time.perf_counter()-start
            error = target-actual
            if not np.isfinite(error).all() or np.any(np.abs(error) > ERROR_STOP):
                raise RuntimeError(f"初次补偿试验跟踪异常，中止：{error}")

            prediction = np.full(2, np.nan)
            inference_ms = np.nan
            u = np.zeros(2)
            # Before sending command k, predict the error of sample k+1.
            if k < motion_steps:
                q_next, v_next, a_next = plan[k+1]
                X = make_features(q_next, v_next, a_next, actual, error)
                inference_start = time.perf_counter()
                prediction = predict(X)[0]
                inference_ms = (time.perf_counter()-inference_start)*1000
                u = compensation(prediction, alpha, t, T)

            # No compensation at t=T or during the following hold.
            command = target + u
            if time.perf_counter() >= start+t+dt:
                raise RuntimeError("本拍计算超过采样周期，中止而非追发指令")
            sent = send_position(robot, action, JOINTS, command, task, u)
            command_time = time.perf_counter()-start
            for j, name in enumerate(JOINTS):
                rows.append([
                    t, actual_time, name, target[j], u[j], command[j],
                    sent[name], actual[j], error[j], velocity[j], acceleration[j],
                    "motion" if k <= motion_steps else "hold",
                    prediction[j], inference_ms, command_time,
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
        print("实验数据目录：", out)
    return pd.DataFrame(rows, columns=FIELDS)


def metrics(df):
    records = []
    for name in JOINTS:
        g = df[df["joint"] == name].sort_values("planned_time")
        motion = g[g["phase"] == "motion"]
        hold = g[g["phase"] == "hold"]
        e = motion["error"].to_numpy()
        records.append({
            "joint": name,
            "MAE": float(np.mean(np.abs(e))),
            "RMSE": float(np.sqrt(np.mean(e**2))),
            "Max_Error": float(np.max(np.abs(e))),
            "Final_Error": float(abs(e[-1])),
            "Hold_Final_Error": float(abs(hold["error"].iloc[-1])),
            "Hold_Last_0.5s_MAE": float(hold.tail(10)["error"].abs().mean()),
        })
    return pd.DataFrame(records).set_index("joint")


def report(df, baseline, out):
    import matplotlib.pyplot as plt

    b, m = metrics(baseline), metrics(df)
    comparison = pd.concat({"Baseline": b, "MLP": m}, axis=1)
    comparison[("Comparison", "RMSE_improvement_pct")] = (
        100*(b["RMSE"]-m["RMSE"])/b["RMSE"]
    )
    comparison.to_csv(out/"metrics.csv")
    print("========== 运动阶段跟踪误差 ==========")
    print(comparison.to_string())
    for j in JOINTS:
        g = df[(df["joint"] == j) & (df["phase"] == "motion")]
        print(f"{j} 最大绝对补偿: {g['mlp_u'].abs().max():.6f} deg")
    g = df[df["joint"] == JOINTS[0]].sort_values("planned_time")
    elapsed = g["actual_time"].diff().dropna()*1000
    print(f"推理平均/最大: {g['inference_ms'].mean():.3f} / {g['inference_ms'].max():.3f} ms")
    print(f"实际反馈间隔平均/最大: {elapsed.mean():.3f} / {elapsed.max():.3f} ms")
    print("命令下发完成晚于下一计划时刻的次数:",
          int((g["command_time"] > g["planned_time"]+0.05).sum()))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, name in enumerate(JOINTS):
        base = baseline[baseline["joint"] == name]
        run = df[df["joint"] == name]
        t = run["planned_time"]
        axes[i,0].plot(t, run["target"], "--", label="Target")
        axes[i,0].plot(base["planned_time"], base["actual"], label="Baseline actual")
        axes[i,0].plot(t, run["actual"], label="MLP actual")
        axes[i,1].plot(base["planned_time"], base["error"], label="Baseline")
        axes[i,1].plot(t, run["error"], label="MLP")
        axes[i,1].axhline(0, color="black", linewidth=.8)
        axes[i,2].plot(t, run["mlp_u"], label="MLP compensation")
        for ax, title in zip(axes[i], ["Position", "Tracking error", "Compensation"]):
            ax.axvline(4, linestyle=":", color="gray")
            ax.set_title(name + " " + title)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("deg")
            ax.grid(True)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"tracking_comparison.png", dpi=300)
    plt.close(fig)


def live(predict, task, baseline, shadow, alpha):
    sys.path.insert(0, str(ROOT/"scripts/mult"))
    from experiment import (
        calculate_coefficients, quintic_interpolation, read_pose, joint_vector,
        wait_until, send_position, move_to_start, check_reference,
    )
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    helpers = (
        calculate_coefficients, quintic_interpolation, read_pose, joint_vector,
        wait_until, send_position, move_to_start, check_reference,
    )
    key = hashlib.sha256(json.dumps(
        [task["task_id"], CONDITIONS], ensure_ascii=False
    ).encode()).hexdigest()[:16]
    reference = json.loads((ROOT/"data/references"/f"{key}.json").read_text())
    config = SO101FollowerConfig(
        port="/dev/so101_follower", id="so101_follower_v2", use_degrees=True,
    )
    robot = SO101Follower(config)
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated or not config.use_degrees:
            raise RuntimeError("请检查校准和角度模式")
        pose = read_pose(robot)
        check_reference(pose, reference, task)
        q = joint_vector(pose, JOINTS)
        if np.any(q < task["command_min"]) or np.any(q > task["command_max"]):
            raise RuntimeError("当前姿态超出已确认复位指令范围")
        print("当前姿态：", pose)
        print("任务：", task["start"], "->", task["goal"])
        print(f"alpha={alpha}, compensation cap={CAP} deg")
        print("可能的运动指令包络：",
              np.minimum(task["start"],task["goal"])-CAP,
              np.maximum(task["start"],task["goal"])+CAP)
        if input("确认实际运动空间及复位、补偿范围后输入 y：").strip().lower() != "y":
            return
        out = DATA_DIR.parent.parent/"deployment"/(
            "compensation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        out.mkdir(parents=True, exist_ok=False)
        df = capture(robot, task, reference, predict, helpers, out, alpha, shadow)
    finally:
        if robot.is_connected:
            robot.disconnect()
    report(df, baseline, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=.25)
    parser.add_argument("--shadow", type=Path, default=SHADOW)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("alpha 必须在0到1之间")
    task = load_task()
    baseline = load_shadow(args.shadow, task)
    predictor = load_predictor()
    preview(predictor, task, baseline, args.shadow, args.alpha)
    if args.live:
        live(predictor, task, baseline, args.shadow, args.alpha)
