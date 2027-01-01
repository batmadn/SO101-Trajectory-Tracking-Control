# SO-ARM101 Pro · 2026-12-30 离线整理

从 [阶段总结](07_summary/实验阶段总结.md)、[运行索引](07_summary/experiment_index.csv) 和 [论文图表](07_summary/论文图表索引.md) 开始。01 为单关节，02 为正式双关节，03 为五关节探索，04 为中止，05 为历史调试。06 仅预留数据、训练与部署目录。07 保存总表和核验记录，08 保存 320 DPI PNG 与矢量 PDF。

在项目根执行 `.venv/bin/python -B experiments/organized_20261230/organize.py`。只使用离线文件，不导入控制模块。重复运行写回同名成果。首次快照覆盖项目普通文件及 ZIP 成员，排除本目录、.venv 和 .git。源集合或内容变化时停止，避免混入后续批次。清单路径相对项目根，!/ 表示压缩包成员。索引 folder 相对此目录，其他源路径相对项目根。无独立编号的历史数据以文件主名作索引，空白表示未知或不适用。历史起止取首末目标，时长与周期取规划时间末值与相邻差中位数。

各运行目录保留原件副本，recomputed.json 为重算值。per_run_metrics.csv 包含全部类别，正式筛选用 formal=True。comparison_summary 仅使用正式组。角度用度，时间用秒。误差为目标减反馈。沿用 scripts/analysis/reports.py 口径，motion 指标截至 3 s，final 为运动末点，保持末窗为 [4.5, 5] s 共 11 点，不等同于稳态。dt 取同关节全记录 actual_time 差分，阶跃取 time。补偿峰值取全记录绝对最大值。target_delta、actual_delta 为分析段末减首，hold_end_delta 为保持结束反馈减首反馈。recorded 表示无阶段标记的整段记录，partial 仅描述中止前片段。
