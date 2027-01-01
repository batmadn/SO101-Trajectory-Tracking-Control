from pathlib import Path
from datetime import datetime
import json

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plot

from model import ErrorMLP


DATA_dir = Path(
    "/home/nuke/robot_arm_project/experiments/"
    "organized_20261230/06_mlp/dataset/"
    "multi_duration_20261231_122346_656499"
)

TRAIN_DIR = DATA_dir.parent.parent / "training"
split = "test"  # val: 验证集；test: 4秒留出测试集
joints = ["shoulder_pan.pos", "wrist_roll.pos"]


def predict(model_path, df):
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    features = checkpoint["features"]
    labels = checkpoint["labels"]

    X = torch.tensor(
        df[features].to_numpy(),
        dtype=torch.float32
    )
    X = (X - checkpoint["input_mean"]) / checkpoint["input_scale"]

    net = ErrorMLP(len(features), len(labels))
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()

    with torch.no_grad():
        prediction = net(X)

    return prediction.numpy()


def evaluate(y_true, y_pred):
    error = y_true - y_pred
    mae = np.mean(np.abs(error), axis=0)
    rmse = np.sqrt(np.mean(error**2, axis=0))
    max_error = np.max(np.abs(error), axis=0)
    return mae, rmse, max_error


def save_results(df, y_true, predictions, out):
    # 1. 全部采样点的总体指标
    records = []

    for name, prediction in predictions.items():
        mae, rmse, max_error = evaluate(y_true, prediction)

        print(f"\n========== {name} ==========")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("Max Error:", max_error)
        print("Overall RMSE:", np.sqrt(np.mean((y_true - prediction)**2)))

        for i, joint in enumerate(joints):
            records.append([name, joint, mae[i], rmse[i], max_error[i]])

    columns = ["method", "joint", "MAE", "RMSE", "max_error"]
    pd.DataFrame(records, columns=columns).to_csv(
        out / "metrics.csv", index=False
    )

    # 2. 保存每个采样点的真实误差和预测误差
    samples = df[["run_id", "duration_s", "time_now", "time_next"]].copy()

    for i, prefix in enumerate(["pan", "roll"]):
        samples[f"{prefix}_true_error"] = y_true[:, i]
        for name, prediction in predictions.items():
            samples[f"{prefix}_{name}"] = prediction[:, i]

    samples.to_csv(out / "predictions.csv", index=False)

    # 3. 按完整实验分别计算指标和绘图
    run_records = []

    for run_id, group in df.groupby("run_id", sort=False):
        mask = (df["run_id"] == run_id).to_numpy()
        times = group["time_next"].to_numpy()
        fig, axes = plot.subplots(2, 2, figsize=(15, 9))

        for name, prediction in predictions.items():
            mae, rmse, max_error = evaluate(
                y_true[mask], prediction[mask]
            )
            for i, joint in enumerate(joints):
                run_records.append([
                    run_id, group["duration_s"].iloc[0],
                    name, joint, mae[i], rmse[i], max_error[i]
                ])

        for i, joint in enumerate(joints):
            ax = axes[i, 0]
            ax.plot(times, y_true[mask, i], color="black",
                    linewidth=2, label="True Error")

            for name, prediction in predictions.items():
                ax.plot(times, prediction[mask, i], label=name)

            ax.set_title(f"{joint} Error Prediction")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Tracking Error (deg)")
            ax.legend()
            ax.grid()

            ax = axes[i, 1]

            for name, prediction in predictions.items():
                ax.plot(
                    times,
                    y_true[mask, i] - prediction[mask, i],
                    label=name
                )

            ax.axhline(0, color="black", linestyle="--")
            ax.set_title(f"{joint} Prediction Residual")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Prediction Error (deg)")
            ax.legend()
            ax.grid()

        fig.suptitle(run_id)
        fig.tight_layout()
        fig.savefig(out / f"{run_id}_prediction.png", dpi=300)
        plot.close(fig)

    run_result = pd.DataFrame(
        run_records,
        columns=["run_id", "duration_s", *columns]
    )
    run_result.to_csv(out / "per_run_metrics.csv", index=False)

    # 4. 重复实验的均值与样本标准差
    summary = run_result.groupby(["method", "joint"], sort=False).agg(
        n=("RMSE", "size"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std")
    ).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    print("\n========== 重复实验统计 ==========")
    print(summary.to_string(index=False))


def main():
    df = pd.read_csv(DATA_dir / f"{split}.csv")

    model_a_path = sorted(
        TRAIN_DIR.glob(f"{DATA_dir.name}_model_A_*/best_model.pth")
    )[-1]

    model_b_path = sorted(
        TRAIN_DIR.glob(f"{DATA_dir.name}_model_B_*/best_model.pth")
    )[-1]

    print("数据集：", split, "样本数：", len(df))
    print("Model A:", model_a_path)
    print("Model B:", model_b_path)

    y_true = df[["pan_error_next", "roll_error_next"]].to_numpy()
    y_a = predict(model_a_path, df)
    y_b = predict(model_b_path, df)
    y_persistence = df[["pan_error_now", "roll_error_now"]].to_numpy()
    y_constant = (
        df[["pan_target_next", "roll_target_next"]].to_numpy()
        - df[["pan_actual_now", "roll_actual_now"]].to_numpy()
    )

    predictions = {
        "Persistence": y_persistence,
        "Constant Position": y_constant,
        "Model A": y_a,
        "Model B": y_b
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = DATA_dir.parent.parent / "evaluation" / f"{split}_{timestamp}"
    out.mkdir(parents=True, exist_ok=False)

    # 记录来源，便于论文实验复现
    info = {
        "split": split,
        "dataset": str(DATA_dir),
        "model_a": str(model_a_path),
        "model_b": str(model_b_path)
    }
    (out / "evaluation_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )

    save_results(df, y_true, predictions, out)
    print("\n评价结果保存到：", out)


if __name__ == "__main__":
    main()
