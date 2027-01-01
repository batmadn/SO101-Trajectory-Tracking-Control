from pathlib import Path
from datetime import datetime
from copy import deepcopy
import json

import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

from model import ErrorMLP

# 1. 实验参数
torch.manual_seed(42)
DATA_DIR = Path(
    "/home/nuke/robot_arm_project/experiments/"
    "organized_20261230/06_mlp/dataset/"
    "multi_duration_20261231_122346_656499"
)
MODEL_TYPE = "B"   # A: 6个特征；B: 10个特征
epochs = 300
batch_size = 32
lr = 0.001

# 2. 读取训练集和验证集，以及特征顺序
meta = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
features = meta[f"features_{MODEL_TYPE}"]
labels = meta["labels"]

def load_data(file_name):
    df = pd.read_csv(DATA_DIR / file_name)
    X = torch.tensor(df[features].to_numpy(), dtype=torch.float32)
    Y = torch.tensor(df[labels].to_numpy(), dtype=torch.float32)
    return X, Y

X_train, Y_train = load_data("train.csv")
X_val, Y_val = load_data("val.csv")

# 3. 标准化：只使用训练集的均值与标准差
mean = X_train.mean(dim=0)
std = X_train.std(dim=0, unbiased=False)
scale = torch.where(std > 1e-8, std, torch.ones_like(std))

X_train = (X_train - mean) / scale
X_val = (X_val - mean) / scale

# 4. 创建数据集、模型、损失函数和优化器
dataset = TensorDataset(X_train, Y_train)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

model = ErrorMLP(len(features), len(labels))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

train_history = []
val_history = []
best_loss = float("inf")

# 5. 训练与验证
for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for x_batch, y_batch in loader:
        y_pred = model(x_batch)
        loss = criterion(y_pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)

    train_loss = total_loss / len(dataset)

    model.eval()
    with torch.no_grad():
        val_pred = model(X_val)
        val_loss = criterion(val_pred, Y_val).item()

    train_history.append(train_loss)
    val_history.append(val_loss)

    if val_loss < best_loss:
        best_loss = val_loss
        best_epoch = epoch + 1
        best_state = deepcopy(model.state_dict())

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}: Train={train_loss:.6f}, Val={val_loss:.6f}")

# 6. 保存最佳模型，而不是最后一轮模型
out = DATA_DIR.parent.parent / "training" / (
    f"{DATA_DIR.name}_model_{MODEL_TYPE}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
out.mkdir(parents=True, exist_ok=True)

torch.save({
    "model_state_dict": best_state,
    "input_mean": mean,
    "input_scale": scale,
    "features": features,
    "labels": labels,
    "architecture": [len(features), 32, 32, len(labels)],
    "model_type": MODEL_TYPE,
    "best_epoch": best_epoch,
    "best_val_loss": best_loss,
    "dataset_dir": str(DATA_DIR),
}, out / "best_model.pth")

pd.DataFrame({
    "epoch": range(1, epochs + 1),
    "train_loss": train_history,
    "val_loss": val_history,
}).to_csv(out / "loss_history.csv", index=False)

# 7. 绘图
plt.figure(figsize=(9, 5))
plt.plot(range(1, epochs + 1), train_history, label="Train")
plt.plot(range(1, epochs + 1), val_history, label="Validation")
plt.xlabel("Epoch")
plt.ylabel("MSE (deg²)")
plt.title(f"SO101 Error MLP - Model {MODEL_TYPE}")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig(out / "loss_curve.png", dpi=300)

print(f"最佳轮数：{best_epoch}")
print(f"最佳验证 MSE：{best_loss:.6f}")
print(f"训练结果保存到：{out}")
plt.show()
