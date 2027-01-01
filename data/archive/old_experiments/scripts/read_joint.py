
from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)
from lerobot.teleoperators.so_leader import (
    SO101Leader,
    SO101LeaderConfig
)
import csv

leader_config = SO101LeaderConfig(
    port="/dev/so101_leader",
    id="so101_leader_v2"
)

follower_config = SO101FollowerConfig(
    port="/dev/so101_follower",
    id="so101_follower_v2"
)

leader_robot = SO101Leader(leader_config)
follower_robot = SO101Follower(follower_config)

try:
    # 连接主从机械臂
    leader_robot.connect(calibrate=False)
    follower_robot.connect(calibrate=False)

    # 检查校准状态
    if not leader_robot.is_calibrated:
        raise RuntimeError("主臂校准异常")

    if not follower_robot.is_calibrated:
        raise RuntimeError("从臂校准异常")

    # 检查角度模式是否一致
    if leader_config.use_degrees != follower_config.use_degrees:
        raise RuntimeError("主从臂位置单位不一致")

    # 获取主从臂当前位置
    temp1 = leader_robot.get_action()
    temp2 = follower_robot.get_observation()

    error = []

    # 遍历关节并计算位置差值
    for name in temp1:
        leader = temp1[name]
        follower = temp2[name]
        position_dif = leader - follower

        error.append([
            name,
            leader,
            follower,
            position_dif
        ])

    # 保存CSV文件
    with open(
        "/home/nuke/robot_arm_project/data/all_joint_error.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "name",
            "leader",
            "follower",
            "position_dif"
        ])

        writer.writerows(error)

    print("实验数据保存成功")
    print(f"共保存了 {len(error)} 组数据")

finally:
    try:
        if follower_robot.is_connected:
            follower_robot.disconnect()

    finally:
        if leader_robot.is_connected:
            leader_robot.disconnect()
