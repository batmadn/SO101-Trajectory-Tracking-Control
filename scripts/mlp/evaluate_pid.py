"""独立测试：比较非学习预测基准、原始 Model B、微调和从头训练。"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from model import ErrorMLP

ROOT = Path(__file__).resolve().parents[2]
MLP_DIR = ROOT / "experiments/organized_20261230/06_mlp"
JOINTS = ["shoulder_pan.pos", "wrist_roll.pos"]


def predict(path, df, features, labels):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if list(ck["features"]) != features or list(ck["labels"]) != labels:
        raise ValueError(f"特征或标签顺序不匹配: {path}")
    X = torch.tensor(df[features].to_numpy(), dtype=torch.float32)
    X = (X - ck["input_mean"]) / ck["input_scale"]
    net = ErrorMLP(len(features), len(labels))
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    with torch.no_grad():
        return net(X).numpy()


def metrics(true, pred):
    r = true - pred
    return np.mean(abs(r), axis=0), np.sqrt(np.mean(r**2, axis=0)), np.max(abs(r), axis=0)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=None)
    args = parser.parse_args()
    training = args.training or sorted(
        (MLP_DIR / "training").glob("pid_residual_*_transfer_*"))[-1]
    manifest = json.loads((training / "training_manifest.json").read_text())
    dataset = Path(manifest["dataset_dir"])
    orig = Path(manifest["source_checkpoint"])
    if file_sha256(orig) != manifest["source_sha256"]:
        raise ValueError("原模型 checkpoint 已变化")
    if file_sha256(dataset / "manifest.json") != manifest["dataset_manifest_sha256"]:
        raise ValueError("数据集 manifest 已变化")

    meta = json.loads((dataset / "manifest.json").read_text())
    features, labels = meta["features_B"], meta["labels"]
    df = pd.read_csv(dataset / "test.csv")
    y_true = df[labels].to_numpy()
    paths = {
        "Original B": orig,
        "Finetuned B": training / "finetuned/best_model.pth",
        "Scratch B": training / "scratch/best_model.pth",
    }
    predictions = {
        "Persistence": df[["pan_error_now", "roll_error_now"]].to_numpy(),
        "Constant Position": (
            df[["pan_target_next", "roll_target_next"]].to_numpy()
            - df[["pan_actual_now", "roll_actual_now"]].to_numpy()
        ),
    }
    predictions.update({name: predict(p, df, features, labels) for name, p in paths.items()})
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = MLP_DIR / "evaluation" / f"pid_residual_test_{stamp}"
    out.mkdir(parents=True)
    print("test samples:", len(df), "runs:", df.run_id.nunique())

    summary, per_run = [], []
    for name, pred in predictions.items():
        mae, rmse, max_err = metrics(y_true, pred)
        overall = np.sqrt(np.mean((y_true - pred)**2))
        print(f"\n{name}: MAE={mae}, RMSE={rmse}, Overall RMSE={overall:.6f}")
        for i, joint in enumerate(JOINTS):
            summary.append([name, joint, mae[i], rmse[i], max_err[i]])
        summary.append([name, "overall", np.mean(abs(y_true-pred)), overall, np.max(abs(y_true-pred))])
        for run_id in df.run_id.unique():
            mask = (df.run_id == run_id).to_numpy()
            a, r, m = metrics(y_true[mask], pred[mask])
            for i, joint in enumerate(JOINTS):
                per_run.append([run_id, name, joint, a[i], r[i], m[i]])

    cols = ["method", "joint", "MAE", "RMSE", "max_error"]
    pd.DataFrame(summary, columns=cols).to_csv(out / "metrics.csv", index=False)
    per = pd.DataFrame(per_run, columns=["run_id", *cols])
    per.to_csv(out / "per_run_metrics.csv", index=False)
    per.groupby(["method", "joint"]).RMSE.agg(["count", "mean", "std"]).to_csv(out / "repeated_summary.csv")

    combined = df[["run_id", "duration_s", "time_next", *labels]].copy()
    for name, pred in predictions.items():
        for i, prefix in enumerate(["pan", "roll"]):
            combined[f"{name}_{prefix}_pred"] = pred[:, i]
    combined.to_csv(out / "predictions.csv", index=False)

    for run_id, group in df.groupby("run_id", sort=False):
        idx = group.sort_values("time_next").index.to_numpy()
        t = df.loc[idx, "time_next"].to_numpy()
        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        for i, joint in enumerate(JOINTS):
            axes[i, 0].plot(t, y_true[idx, i], color="black", label="True error")
            for name, pred in predictions.items():
                axes[i, 0].plot(t, pred[idx, i], label=name, linewidth=1)
                axes[i, 1].plot(t, y_true[idx, i]-pred[idx, i], label=name, linewidth=1)
            axes[i, 1].axhline(0, color="black", linestyle="--")
            for k, title in enumerate(["Error prediction", "Prediction residual"]):
                axes[i, k].set(title=f"{joint}: {title}", xlabel="Time (s)", ylabel="deg")
                axes[i, k].grid(alpha=.3)
                axes[i, k].legend(fontsize=7)
        fig.suptitle(run_id)
        fig.tight_layout()
        fig.savefig(out / f"{run_id}.png", dpi=200)
        plt.close(fig)
    (out / "evaluation_manifest.json").write_text(json.dumps({
        "training_dir": str(training), "dataset_dir": str(dataset), "split": "test",
        "checkpoints": {k: {"path": str(p), "sha256": file_sha256(p)} for k,p in paths.items()},
        "samples": len(df), "runs": df.run_id.unique().tolist(),
    }, indent=2), encoding="utf-8")
    print("评价结果:", out)
    print("仅误差预测评价，不表示实际联合补偿后的跟踪性能。")


if __name__ == "__main__":
    main()
