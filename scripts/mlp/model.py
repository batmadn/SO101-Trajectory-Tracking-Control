import torch
import torch.nn as nn

class ErrorMLP(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, output_dim)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x

if __name__ == "__main__":
    model = ErrorMLP(10, 2)

    X = torch.randn(64, 10)

    Y = model(X)

    print("输入形状:", X.shape)
    print("输出形状:", Y.shape)
    print("网络结构:", model)

    print(
        "总参数量:",
        sum(p.numel() for p in model.parameters())
    )