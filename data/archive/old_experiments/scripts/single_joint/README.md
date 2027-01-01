# SO101 单关节实验

在项目根目录使用原有 Python 环境。数据保存在项目的 `data/`，采集脚本按时间戳命名 CSV，不会覆盖历史数据；理论曲线图使用固定文件名，重复运行会覆盖同名 PNG。保留历史结果时请先备份。

## 命名规则

- 脚本：`single_joint_<方法>_<用途>.py`，方法为 linear / cubic / quintic / quintic_pid / step / comparison，用途为 tracking（实机采集）/ analysis（读取 CSV 统计）/ plot（绘图）。
- 数据：`single_joint_<方法>_tracking_<YYYYmmdd_HHMMSS>.csv`；对应图片把 `_tracking_` 换成 `_analysis_` 或 `_plot_`，时间戳与来源 CSV 一致。
- 理论曲线图：`single_joint_<方法>_plot.png`（无时间戳）。

## 离线查看

```bash
python scripts/single_joint/single_joint_comparison_analysis.py
python scripts/single_joint/single_joint_linear_analysis.py
python scripts/single_joint/single_joint_quintic_analysis.py
python scripts/single_joint/single_joint_step_plot.py
python scripts/single_joint/single_joint_quintic_pid_plot.py
```

依次用于三种轨迹对比、线性跟踪统计、五次轨迹最大误差定位、阶跃响应绘图（原 mat/绘图专用2.py）、单关节五次+PID 跟踪绘图。分析脚本自动读取 `data/` 中最新的同名 CSV，并兼容旧文件名。single_joint_linear_plot.py、single_joint_cubic_plot.py 和 single_joint_quintic_plot.py 单独生成理论曲线，使用各自的示例参数。

## 实机脚本

以下脚本会连接从臂 /dev/so101_follower。确认前检查当前姿态、目标位置和关节限位。每次只改变一个关节目标，其余关节仍下发初始位置。

| 脚本 | 关节 | 相对位移 | 时间设置 | 控制方法 |
| --- | --- | --- | --- | --- |
| single_joint_step_hold_tracking.py | shoulder_lift | +50° | 等待 10 s 后读回 | 阶跃保持 |
| single_joint_step_tracking.py | shoulder_pan | +10° | 60 次读回，每次后等待 50 ms | 阶跃 |
| single_joint_linear_tracking.py | shoulder_pan | +10° | 3 s，50 ms | 线性插值 |
| single_joint_cubic_tracking.py | shoulder_pan | +50° | 4 s，60 ms，最后一段 40 ms | 三次多项式 |
| single_joint_quintic_tracking.py | shoulder_pan | +10° | 3 s，50 ms | 五次多项式 |
| single_joint_quintic_pid_tracking.py | shoulder_pan | +5° | 3 s，50 ms | 五次多项式 + 增量式 PID |

跟踪 CSV 中 planned_time 为规划时刻，actual_time 为读取反馈后的时间，error 为 target 减 actual。历史三次轨迹最后一行为 4.02 s，新脚本末点为 4.00 s。比较算法前请统一位移、时长、初始姿态和采样周期。

多关节主从读数、对应绘图和舵机检测仍在上级目录的 read_joint.py、mat/绘图专用.py 和 check_motors.py。
