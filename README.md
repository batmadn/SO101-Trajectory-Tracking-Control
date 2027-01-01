# SO-ARM101 Pro 双关节跟踪实验

在项目根目录使用已有 .venv。新对照实验统一用 scripts/mult/experiment.py。scripts/single 为单关节脚本，single_joint 是兼容链接。旧 mult 入口保留原控制流程和旧输出方式，不会自动进入新统计。旧脚本中部分图和 CSV 用固定文件名，重跑可能覆盖旧工作副本。

## 实验配置

|组别|Kp|Ki|Kd|目的|
|---|---:|---:|---:|---|
|baseline|0|0|0|无外环补偿|
|pd|0.5|0|0.02|考察比例和微分补偿，当前参数未经寻优|
|pid|待定|待定|待定|观察稳态误差、积分累积和过补偿|

config/controllers.json 中 PID 三项留空，确认前程序拒绝运行该组。保留原逐样本增量公式，积分与微分项未额外乘除 dt。未新增补偿限幅或积分抗饱和。轨迹为同步五次多项式，3.0 s，周期 0.05 s，含端点每关节 61 点。

## 运行

以下命令只显示帮助、执行模拟测试和汇总已有结果。

```bash
.venv/bin/python scripts/mult/experiment.py --help
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/analysis/reports.py
```

真机命令模板（替换花括号内容）。--delta 依次是 shoulder_pan.pos、wrist_roll.pos 相对初始位置的有符号角位移，单位为度。--conditions 使用可复现的条件描述，涵盖负载、安装、校准和供电等。--notes 仅供备注。

```text
.venv/bin/python scripts/mult/experiment.py {baseline或pd或pid} --delta {肩部位移} {腕部位移} --conditions "{实验条件}" --notes "{备注}"
```

真机入口会在确认前连接 /dev/so101_follower，使用 so101_follower_v2 和已有校准。核对当前姿态、目标、其他关节保持位置及补偿余量后再输入 y。等待确认期间若姿态变化，请取消重启。每次实验需独立恢复起点，程序不自动回位。

## 数据与统计

- data/组别/csv/编号.csv 和 data/组别/metadata/编号/metadata.json 使用组别及本地微秒时间戳，独占创建。正常结束或 Python 循环异常退出时写入已采集行，断电或强制终止可能丢失缓存。
- 三组均先读反馈再发指令。actual_time 是读完反馈的相对秒数，planned_time 为计划秒数。图按计划时间对齐。target 是期望角度，pid_u 是补偿量，baseline 恒为零。sent 取 send_action 返回值，actual 是本周期发令前的反馈。error = target − actual。速度、加速度单位分别为 °/s 和 °/s²。
- 断开连接后生成 results/组别 下的 tracking 双关节图、error 分关节图、PD/PID 的 compensation 分关节图，以及 metrics 每次一份 JSON。四项指标单位均为度，final_error 是最后采样点的有符号误差，未增加保持阶段，不能单独代表稳态误差。
- reports.py 输出 JSON，按完整初始姿态、目标、时间、周期、关节、单位、设备、采样协议和条件文本严格匹配，再按控制类型及增益分组。微小姿态差异也会分组。仅统计有指标文件的新实验。每项给出均值和样本标准差，单次标准差为 null。按关节比较各组平均 RMSE，改善率 = (Baseline 均值 − 控制组均值) / Baseline 均值 × 100%。无匹配基准或分母为零时为 null。

## 历史记录

data/archive/old_experiments 保存整理前的脚本及 data 根目录 9 份 CSV、15 张 PNG 的快照。旧 PID 图片 8 张和 CSV 3 份仅保留归档副本，其他工作副本留在原位。更早的 archive/single_joint_20261227_192526 保持原状。docs/inventory.csv 列出两个归档的脚本、数据和图片摘要及 SHA-256。

|原文件时间|原标签|肩部起点 → 终点 (°)|腕部起点 → 终点 (°)|肩部 RMSE (°)|腕部 RMSE (°)|
|---|---|---|---|---:|---:|
|20261228_182226|tracking|25.978 → 30.978|−0.132 → 2.868|0.5552|0.5829|
|20261229_230627|pid_tracking|14.022 → 19.022|−2.330 → 2.670|0.1516|0.1611|
|20261230_110939|pid_tracking|19.121 → 24.121|2.945 → 7.945|0.3859|0.3792|

表中起终点取自 target。旧 tracking 发令后读反馈，旧 pid_tracking 发令前读反馈、发令后记时。历史文件缺少独立增益与条件记录，无法仅凭文件名确认 PD 或 PID。三次起点不同，不计算跨组改善率。
