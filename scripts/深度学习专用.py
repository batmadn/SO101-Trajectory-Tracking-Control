import torch
import torch.nn as nn
#深度学习步骤，数据预处理，设置激活函数，训练,前向传播，反向传播，梯度更新这个已经包含了，模型预测
x = torch.tensor([1.0,2.0,3.0]).reshape(-1,1)
y = torch.tensor([8.0,9.0,10.0]).reshape(-1,1)


model = nn.Sequential(
    nn.Linear(1,5),
    nn.ReLU(),
    nn.Linear(5,1)
)
criterion = nn.MSELoss()
epochs=1000
omptimizer = torch.optim.SGD(model.parameters(),lr=0.01)
for epoch in range(epochs):
    y_pred = model(x)
    loss = criterion(y_pred,y)
    omptimizer.zero_grad()
    loss.backward()
    omptimizer.step()
    if epoch % 100 == 0:
        print(epoch, loss.item())

# 6. 模型预测
model.eval()

with torch.no_grad():
    y_pred = model(x)

    print("预测结果：")
    print(y_pred)

    print("最终损失：", criterion(y_pred, y).item())

# 7. 查看训练后的参数
for name, param in model.named_parameters():
    print(f"\n参数名称：{name}")
    print(f"参数形状：{param.shape}")
    print(f"参数数值：{param.detach()}")