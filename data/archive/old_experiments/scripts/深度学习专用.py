import torch
import torch.nn as nn

x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).unsqueeze(1)   # [5,1]
y_true = torch.tensor([3.0, 5.0, 7.0, 9.0, 11.0]).unsqueeze(1)  # [5,1]

model = nn.Sequential(
    nn.Linear(1, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
)

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(1000):
    y_pred = model(x)
    
    print(f"y_pred的形状为:{y_pred.shape}")
    loss = torch.mean((y_pred - y_true) ** 2)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(epoch, loss.item())

print("final loss:", loss.item())