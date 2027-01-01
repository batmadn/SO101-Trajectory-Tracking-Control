from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)
import time


follower_config = SO101FollowerConfig(
    port="/dev/so101_follower",
    id="so101_follower_v2"
)

follower_robot = SO101Follower(follower_config)

try:
    follower_robot.connect(calibrate=False)

    if not follower_config.use_degrees:
        raise RuntimeError("当前不是角度模式")

    if not follower_robot.is_calibrated:
        raise RuntimeError("机械臂校准异常")

    present_position = follower_robot.get_observation()
    action = {k: v for k, v in present_position.items() if k.endswith(".pos")}
    joint = "shoulder_lift.pos"
    action[joint] = present_position[joint] + 50
    print(f"初始位置：{present_position[joint]:.3f}")
    print(f"期望位置：{action[joint]:.3f}")


    confirm = input("确认运动范围安全后，输入 y 执行：")

    if confirm.strip().lower() == "y":

        # 发送运动指令
        sent_action = follower_robot.send_action(action)
        time.sleep(10)

        # 读取实际位置
        temp1 = follower_robot.get_observation()

        # 计算绝对误差
        k = abs(sent_action[joint] - temp1[joint])
        print(f"下发位置：{sent_action[joint]:.3f}")
        print(f"实际位置：{temp1[joint]:.3f}")
        print(f"绝对误差：{k:.3f}")

    else:
        print("已取消运动")

finally:
    if follower_robot.is_connected:
        follower_robot.disconnect()
