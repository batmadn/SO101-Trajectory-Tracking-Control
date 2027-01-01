"""适用于任意数量运动关节的实验分析及同条件统计。"""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


def report(root, meta, rows):
    from matplotlib.figure import Figure

    if meta["status"] != "completed" or len(rows) != meta["expected_rows"]:
        raise ValueError("不完整实验不能生成正式指标")
    mode, run = meta["control"], meta["run_id"]
    out = root / "results" / mode
    T = meta["duration"]
    hold = meta["hold"]

    def save(fig, kind, suffix):
        path = out / kind / f"{run}_{suffix}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            fig.savefig(f, format="png", dpi=180)
        fig.clear()

    n = len(meta["joints"])
    height = max(5, 2.5*n)
    tracking = Figure(figsize=(12, height), layout="constrained")
    errors_fig = Figure(figsize=(12, height), layout="constrained")
    compensation = Figure(figsize=(12, height), layout="constrained")
    axes = zip(meta["joints"], tracking.subplots(n, 1, squeeze=False).ravel(),
               errors_fig.subplots(n, 1, squeeze=False).ravel(),
               compensation.subplots(n, 1, squeeze=False).ravel())
    metrics = {}

    for joint, ax, err_ax, u_ax in axes:
        samples = [r for r in rows if r[2] == joint]
        times, measured_time, _, target, u, sent, actual, errors, _, _, phases = zip(*samples)
        motion = [r for r in samples if r[10] == "motion"]
        # 末端保持阶段最后 0.5 s；尚未完全稳定时不能称真实稳态误差。
        window = [r for r in samples if r[10] == "hold"
                  and r[0] >= T + hold - 0.5 - 1e-9]
        if not motion or not window:
            raise ValueError("缺少运动阶段或保持阶段采样")
        e = [r[7] for r in motion]
        w = [r[7] for r in window]
        period = [b-a for a, b in zip(measured_time, measured_time[1:])]
        metrics[joint] = dict(
            MAE=mean(map(abs, e)),
            RMSE=math.sqrt(mean(x*x for x in e)),
            max_absolute_error=max(map(abs, e)),
            final_error=abs(e[-1]),
            final_signed_error=e[-1],
            hold_window_MAE=mean(map(abs, w)),
            hold_window_signed_error=mean(w),
            hold_window_actual_range=max(r[6] for r in window)-min(r[6] for r in window),
            max_abs_compensation=max(map(abs, u)),
            mean_dt=mean(period),
            max_dt=max(period),
            max_abs_timing_error=max(abs(a-b) for a,b in zip(measured_time,times))
        )
        ax.plot(times, target, "--", label="Target")
        ax.plot(times, sent, ":", label="Sent command")
        ax.plot(times, actual, label="Actual feedback")
        ax.set(title=f"{joint} | {mode.upper()}", ylabel="Position (deg)")
        ax.legend()
        err_ax.axhline(0, color="gray", lw=.8)
        err_ax.plot(times, errors, color="tab:red")
        err_ax.set(title=joint, ylabel="Tracking error (deg)")
        u_ax.axhline(0, color="gray", lw=.8)
        u_ax.plot(times, u, color="tab:purple")
        u_ax.set(title=joint, ylabel="Compensation (deg)")
        for panel in (ax, err_ax, u_ax):
            panel.axvline(T, color="gray", linestyle="--", lw=.8)
            panel.axvspan(T, T + hold, color="gray", alpha=.08)
            panel.set_xlabel("Planned time (s)")
            panel.grid(alpha=.25)

    save(tracking, "tracking", "tracking")
    save(errors_fig, "error", "error")
    if mode != "baseline":
        save(compensation, "compensation", "compensation")
    else:
        compensation.clear()

    path = out / "metrics" / f"{run}_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)

    for joint, m in metrics.items():
        print(f"\n========== {joint} ==========")
        for key, val in m.items():
            print(f"{key:26s} {val:.6f}")
    print("\n指标文件：", path)


def summary(root):
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted((root / "data").glob("*/metadata/*/metadata.json")):
        meta = json.loads(path.read_text())
        if (meta.get("protocol") != "quintic_fixed_read_before_send_v2"
                or meta.get("status") != "completed"
                or meta.get("actual_rows") != meta.get("expected_rows")):
            continue
        mode, run = meta["control"], meta["run_id"]
        metrics = root / "results" / mode / "metrics" / f"{run}_metrics.json"
        if not metrics.exists():
            continue
        # 不按浮点实际起点严格相等分组；实际起点仍完整保存在每次元数据。
        match = {k: meta[k] for k in (
            "task_id", "nominal_start", "target", "duration", "period", "hold",
            "joints", "reference_pose", "conditions", "unit", "protocol",
            "robot_id", "task_config"
        )}
        key = json.dumps(match, sort_keys=True, ensure_ascii=False)
        group = (mode, meta["Kp"], meta["Ki"], meta["Kd"])
        groups[key][group].append((run, json.loads(metrics.read_text())))

    for key, variants in groups.items():
        match = json.loads(key)
        for joint in match["joints"]:
            baseline = variants.get(("baseline", 0, 0, 0))
            ref = mean(m[joint]["RMSE"] for _, m in baseline) if baseline else None
            for (mode, kp, ki, kd), records in variants.items():
                stats = {}
                for metric in records[0][1][joint]:
                    vals = [m[joint][metric] for _, m in records]
                    stats[metric] = dict(mean=mean(vals), std=stdev(vals) if len(vals)>1 else None)
                improvement = (100 * (ref - stats["RMSE"]["mean"]) / ref
                               if ref and mode != "baseline" else None)
                yield dict(match=match, joint=joint, control=mode, Kp=kp, Ki=ki, Kd=kd,
                           n=len(records), runs=[r for r, _ in records], metrics=stats,
                           rmse_improvement_percent=improvement)


def main():
    root = Path(__file__).resolve().parents[2]
    results = list(summary(root))
    if not results:
        print("暂无完整 v2 实验数据")
        return
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    name = "comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = out / (name + ".json")
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    csv_path = out / (name + ".csv")
    keys = list(results[0]["metrics"])
    with csv_path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "task_id", "conditions", "joint", "control", "Kp", "Ki", "Kd", "n"]
                        + [f"{k}_{s}" for k in keys for s in ("mean", "std")]
                        + ["rmse_improvement_percent"])
        group_ids = {}
        for r in results:
            match_key = json.dumps(r["match"], sort_keys=True, ensure_ascii=False)
            group = group_ids.setdefault(match_key, len(group_ids) + 1)
            writer.writerow([group, r["match"]["task_id"], r["match"]["conditions"],
                             r["joint"], r["control"], r["Kp"], r["Ki"], r["Kd"], r["n"]]
                            + [r["metrics"][k][s] for k in keys for s in ("mean", "std")]
                            + [r["rmse_improvement_percent"]])
            print(f"组 {group} | {r['joint']} | {r['control']} | n={r['n']} | "
                  f"MAE={r['metrics']['MAE']['mean']:.4f} | "
                  f"RMSE={r['metrics']['RMSE']['mean']:.4f} | "
                  f"终点误差={r['metrics']['final_error']['mean']:.4f} | "
                  f"保持末段 MAE={r['metrics']['hold_window_MAE']['mean']:.4f} | "
                  f"RMSE 改善率={r['rmse_improvement_percent']}")
    print("对照统计：", csv_path)
    print("完整统计及分组条件：", path)


if __name__ == "__main__":
    main()
