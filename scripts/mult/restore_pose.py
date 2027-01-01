"""只读预览为默认模式。--execute 仍需现场确认。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
task = json.loads((ROOT / "config/task.json").read_text())
key = hashlib.sha256(json.dumps([task["task_id"], "empty_load_pose_A"]).encode()).hexdigest()[:16]
reference = json.loads((ROOT / f"data/references/{key}.json").read_text())
targets = dict(zip(task["joints"], task["start"], strict=True)) | reference
order = ("shoulder_lift.pos", "wrist_flex.pos")
grip = "gripper.pos"
dt = 0.05


def quintic(q0, qf, T, t):
    tau = t / T
    s = 10*tau**3 - 15*tau**4 + 6*tau**5
    return q0 + (qf - q0) * s


def tolerance(name):
    if name == grip:
        return task["gripper_tolerance"]
    return task["start_tolerance" if name in task["joints"] else "other_joint_tolerance"]


def read(robot):
    obs = robot.get_observation()
    pose = {k: float(obs[k]) for k in targets}
    if not all(map(math.isfinite, pose.values())):
        raise RuntimeError("反馈无效")
    return pose


def report(pose, initial):
    ok = True
    for k, target in targets.items():
        err = abs(target - pose[k])
        passed = err <= tolerance(k)
        ok &= passed
        print(f"{k:20} 参考 {target:9.4f} 实际 {pose[k]:9.4f} 绝对误差 {err:.4f} "
              f"{'通过' if passed else '超差'}")
    print(f"夹爪保持目标 {initial[grip]:.4f}，保持误差 {abs(initial[grip]-pose[grip]):.4f}（0–100）")
    print("empty_load_pose_A 姿态判定", "通过" if ok else "未通过")


def plan(initial):
    path = []
    for k in order:
        q = initial[k]
        step = 3
        while abs(targets[k] - q) > 0.7:
            delta = targets[k] - q
            if step < abs(delta) <= step + 1:
                step = abs(delta) / 2
            q += math.copysign(min(step, abs(delta)), delta)
            if abs(targets[k] - q) < 1e-8:
                q = targets[k]
            path.append((k, q))
            step = 8
    return path


def check(pose, command, moving=None):
    for k, value in pose.items():
        limit = 2 if k == moving else 0.7
        if abs(value - command[k]) > limit:
            raise RuntimeError(f"{k} 跟随异常或保持位置漂移，停止下发")
        if k not in order and abs(value - targets[k]) > tolerance(k):
            raise RuntimeError(f"{k} 已超出实验容差，停止下发")


def restore(robot, initial, path):
    bus = robot.bus
    command = initial.copy()
    fresh = read(robot)
    if any(abs(fresh[k] - v) > 0.1 for k, v in initial.items()):
        raise RuntimeError("确认后起点变化，请重新预览")
    check(fresh, command)
    if any(bus.sync_read("Torque_Enable", normalize=False).values()):
        raise RuntimeError("预期力矩关闭，状态已变化")
    # 先按原始编码器值预置全部保持目标，避免启用力矩时追逐旧目标。
    raw = bus.sync_read("Present_Position", normalize=False)
    bus.sync_write("Goal_Position", raw, normalize=False)
    if bus.sync_read("Goal_Position", normalize=False) != raw:
        raise RuntimeError("保持目标回读异常")
    bus.enable_torque()
    time.sleep(0.8)
    for k, goal in path:
        if not all(v == 1 for v in bus.sync_read("Torque_Enable", normalize=False).values()):
            raise RuntimeError("力矩状态异常")
        pose = read(robot)
        check(pose, command)
        q = pose[k]
        if abs(targets[k] - q) <= 0.7:
            continue
        if (goal - q) * (targets[k] - q) <= 0:
            raise RuntimeError("运动方向异常")
        n = math.ceil(max(2, abs(goal - q) / 2) / dt)
        for i in range(1, n + 1):
            start = time.perf_counter()
            check(read(robot), command, k)
            command[k] = quintic(q, goal, n, i)
            robot.send_action({k: command[k]})
            time.sleep(max(0, dt - (time.perf_counter() - start)))
        time.sleep(0.8)
        pose = read(robot)
        remaining = abs(targets[k] - pose[k])
        print(f"{k} 段目标 {goal:.4f} 实际 {pose[k]:.4f} 剩余 {remaining:.4f}", flush=True)
        check(pose, command)
        if remaining >= abs(targets[k] - q):
            raise RuntimeError("未向目标收敛，停止下发")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(
        port="/dev/so101_follower", id="so101_follower_v2", use_degrees=True,
        disable_torque_on_disconnect=False))
    try:
        robot.bus.connect()
        if not robot.is_calibrated or any(robot.bus.sync_read("Operating_Mode", normalize=False).values()):
            raise RuntimeError("校准或位置模式异常")
        initial = read(robot)
        report(initial, initial)
        path = plan(initial)
        print("仅依次移动以下关节，其他关节及夹爪保持。五次插值，每段至少 2 秒，停稳 0.8 秒")
        for i, (k, goal) in enumerate(path, 1):
            print(f"{i:2} {k} -> {goal:.6f}°")
        if not args.execute or not path:
            return
        if input("确认全程空间、限位和空载，允许启用并保持力矩，输入 RESTORE 执行：").strip() != "RESTORE":
            return
        try:
            restore(robot, initial, path)
        finally:
            report(read(robot), initial)
    finally:
        robot.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
