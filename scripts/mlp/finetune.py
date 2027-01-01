"""离线比较：Model B 微调 vs 同结构从头训练。只用 train/val，不读取 test.csv。"""
import argparse
import hashlib
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from model import ErrorMLP

ROOT = Path(__file__).resolve().parents[2]
MLP_DIR = ROOT / "experiments/organized_20261230/06_mlp"
BASE_MODEL = MLP_DIR / "training/multi_duration_20261231_122346_656499_model_B_20261231_122636_329422/best_model.pth"


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(path, features, labels, mean, scale):
    df = pd.read_csv(path)
    X = torch.tensor(df[features].to_numpy(), dtype=torch.float32)
    Y = torch.tensor(df[labels].to_numpy(), dtype=torch.float32)
    return (X - mean) / scale, Y


def fit_model(mode, base, X_train, Y_train, X_val, Y_val, args, out):
    torch.manual_seed(args.seed)
    net = ErrorMLP(X_train.shape[1], Y_train.shape[1])
    if mode == "finetuned":
        net.load_state_dict(base["model_state_dict"])

    # 两组使用相同的学习率、批次顺序、轮数和标准化。
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(X_train, Y_train),
                        batch_size=args.batch_size, shuffle=True, generator=generator)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    def losses():
        net.eval()
        with torch.no_grad():
            return criterion(net(X_train), Y_train).item(), criterion(net(X_val), Y_val).item()

    # 保存 epoch=0，若微调没有改进，也可以保留原始参数。
    train_loss, val_loss = losses()
    history = [[0, train_loss, val_loss]]
    best_loss, best_epoch, best_state = val_loss, 0, deepcopy(net.state_dict())

    for epoch in range(1, args.epochs + 1):
        net.train()
        for x_batch, y_batch in loader:
            pred = net(x_batch)
            loss = criterion(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_loss, val_loss = losses()
        history.append([epoch, train_loss, val_loss])
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(net.state_dict())

        if epoch % 20 == 0 or epoch == args.epochs:
            print(f"{mode:10s} Epoch {epoch:3d}: train={train_loss:.6f}, val={val_loss:.6f}")

    dest = out / mode
    dest.mkdir()
    torch.save({
        "model_state_dict": best_state,
        "input_mean": base["input_mean"],
        "input_scale": base["input_scale"],
        "features": base["features"],
        "labels": base["labels"],
        "architecture": [X_train.shape[1], 32, 32, Y_train.shape[1]],
        "model_type": "B",
        "training_mode": mode,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "dataset_dir": str(args.dataset),
        "source_checkpoint": str(args.base_model),
        "source_sha256": file_sha256(args.base_model),
        "standardization": "reuse original baseline Model B scaler",
    }, dest / "best_model.pth")
    table = pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"])
    table.to_csv(dest / "loss_history.csv", index=False)
    print(f"{mode} best epoch={best_epoch}, val MSE={best_loss:.6f}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset is None:
        args.dataset = sorted((MLP_DIR / "dataset").glob("pid_residual_*"))[-1]
    args.dataset = args.dataset.resolve()
    args.base_model = args.base_model.resolve()
    meta = json.loads((args.dataset / "manifest.json").read_text())
    base = torch.load(args.base_model, map_location="cpu", weights_only=True)
    features, labels = meta["features_B"], meta["labels"]
    if (list(base["features"]) != features or list(base["labels"]) != labels
            or list(base["architecture"]) != [10, 32, 32, 2]):
        raise ValueError("原 Model B 特征顺序、标签或结构与 PID 数据集不一致")
    mean, scale = base["input_mean"], base["input_scale"]
    X_train, Y_train = load_data(args.dataset / "train.csv", features, labels, mean, scale)
    X_val, Y_val = load_data(args.dataset / "val.csv", features, labels, mean, scale)
    print("dataset:", args.dataset)
    print("train:", X_train.shape, Y_train.shape, "val:", X_val.shape, Y_val.shape)

    out = MLP_DIR / "training" / f"{args.dataset.name}_transfer_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    manifest = {
        "dataset_dir": str(args.dataset), "source_checkpoint": str(args.base_model),
        "source_sha256": file_sha256(args.base_model),
        "dataset_manifest_sha256": file_sha256(args.dataset / "manifest.json"),
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
        "seed": args.seed, "standardization": "reuse original baseline Model B scaler",
        "selection": "earliest lowest validation MSE, including epoch zero",
        "methods": ["finetuned", "scratch"],
    }
    histories = {mode: fit_model(mode, base, X_train, Y_train, X_val, Y_val, args, out)
                 for mode in manifest["methods"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (mode, table) in zip(axes, histories.items()):
        ax.plot(table.epoch, table.train_loss, label="Train")
        ax.plot(table.epoch, table.val_loss, label="Validation")
        ax.set(title=mode, xlabel="Epoch", ylabel="MSE (deg²)")
        ax.legend()
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "loss_curves.png", dpi=200)
    plt.close(fig)
    (out / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("训练结果:", out)
    print("未读取测试集，未连接机械臂。")


if __name__ == "__main__":
    main()
