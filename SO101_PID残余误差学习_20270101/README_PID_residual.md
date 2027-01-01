# PID 残余误差 MLP：离线数据构建、微调、评价

## 数据审计（2027-01-01）
15次完成实验，3/4/5秒各5次；双关节 [25,0] → [30,3]，周期0.05秒，保持2秒，PID 参数0.8/0.1/0.05。共3630行原始记录。已核对每次运行行数、时间对齐、误差定义、下发位置与补偿量、原始日志计算的运动阶段RMSE与指标文件。
pid_residual_audit_20270101/ 内有逐批次记录和汇总（均值、样本标准差）。肩关节实际起点有25.274725°和25.450549°两种，腕关节为0.395604°，不是完全相同的起点。当前任务、姿态、空载条件固定，不能推广到其他初始姿态或负载。

## 安装
将压缩包解压至 robot_arm_project，新增三个 scripts/mlp 下的文件。原有 model.py 和原有模型文件不覆盖。
在原有 .venv 中运行；依赖沿用原工程的 pandas、numpy、torch、matplotlib。

    cd ~/robot_arm_project
    source .venv/bin/activate
    python scripts/mlp/build_pid_dataset.py
    python scripts/mlp/finetune.py
    python scripts/mlp/evaluate_pid.py

逐条执行，确认上一条成功后再执行下一条。数据构建仅选择日期为20270101、notes 为 pid_residual_mlp、任务与PID口径符合的15次完整实验；如果后面又采集同名数据导致数量超过15次，程序会提示检查。按完整 run 划分：3/5秒各前4次训练，各最后1次验证；4秒5次全部测试；640/160/400个一步预测样本。

默认 finetune.py 使用原 Model B：
experiments/organized_20261230/06_mlp/training/multi_duration_20261231_122346_656499_model_B_20261231_122636_329422/best_model.pth。
如果路径不同，使用 --base-model /实际路径/best_model.pth。也可通过 --dataset 和 evaluate_pid.py --training 明确选择数据集和训练结果目录，默认选择最新一次对应前缀的目录。

保持源模型的 10 个特征顺序、2 个标签、结构 10→32→32→2 和原输入均值/标准差。原始模型不更新，微调组加载权重然后更新；从头训练组随机初始化，两组使用相同 scaler、Adam、学习率0.0005、batch32、300轮、seed42和批次顺序，默认比较的是固定训练设置下的表现，不是各方法充分调参后的最优表现。以验证集最低 MSE 保存 checkpoint，包括第0轮（如微调无改善，不强制采用训练后的权重）。不使用测试集更新参数或选最佳轮。

评价固定的4秒测试集：Persistence、Constant Position、Original B、Finetuned B、Scratch B。输出总体及分关节MAE/RMSE/max error、逐实验指标、曲线和预测CSV。若微调不优于预测基准，不等同于一定不能控制，但不应宣称预测已提升。

本包构建脚本已在用户提供的真实CSV上运行成功，得到1200个样本；训练和评价程序已通过语法检查，但此执行环境没有PyTorch、原模型权重也未随本次压缩包上传，未实际运行训练与模型推理。请在原项目环境执行，并发回结果。

注意：本包所有脚本仅离线操作，无机械臂连接、无运动指令；预测下一拍 PID 残余误差与联合补偿的实际跟踪精度是两种指标，联合真机控制需另行设计验证。不要直接用预测数据替代实测跟踪误差。PID 积分状态/控制输出未作为输入，是保持原结构的初始方案，若预测不足可用训练/验证集研究包含控制历史的新模型。
