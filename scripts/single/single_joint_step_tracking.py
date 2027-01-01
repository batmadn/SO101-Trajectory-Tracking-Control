from pathlib import Path
from datetime import datetime
from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)
import time
import csv

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

follower_config = SO101FollowerConfig(
    port="/dev/so101_follower",
    id="so101_follower_v2"
)


robot = SO101Follower(follower_config)
try:
    robot.connect(calibrate=False)
    if not follower_config.use_degrees:
        raise RuntimeError("当前不是角度模式")

    if not robot.is_calibrated:
        raise RuntimeError("机械臂校准异常")
    present_position = robot.get_observation()
    action = {k: v for k, v in present_position.items() if k.endswith(".pos")}
    joint = "shoulder_pan.pos"
    records = []
    action[joint] = present_position[joint] + 10
    print(f"{joint}：{present_position[joint]:.3f}° → {action[joint]:.3f}°")
    confirm = input("确认运动安全范围后,请输入y执行:  ")
    if confirm.strip().lower() != "y":
        raise RuntimeError("已经取消实验")
    start = time.perf_counter()
    sent_action = robot.send_action(action)
    for i in range(60):
        elapsed = time.perf_counter() - start
        position = robot.get_observation()
        target = sent_action[joint]
        actually = position[joint]
        error = target - actually
        records.append([elapsed,target,actually,error])
        time.sleep(0.05)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = DATA_DIR / f"single_joint_step_tracking_{timestamp}.csv"

    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "target", "actual", "error"])
        writer.writerows(records)
    print("实验数据保存成功")
    print(f"共保存了 {len(records)} 组数据")
finally:
    if robot.is_connected:
        robot.disconnect()
