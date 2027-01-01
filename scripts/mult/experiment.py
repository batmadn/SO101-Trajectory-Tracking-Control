"""SO-ARM101 Pro:可配置多关节 Baseline / PD / PID 对比实验。"""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from reports import report

class IncrementalPID:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.u = 0.0
        self.e1 = 0.0
        self.e2 = 0.0

    def update(self, target, actual):
        error = target - actual

        delta_u = (
            self.kp * (error - self.e1)
            + self.ki * error
            + self.kd * (error - 2 * self.e1 + self.e2)
        )
        self.u += delta_u
        self.e2, self.e1 = self.e1, error

        return self.u                     # 更新位置控制量


# 求解五次多项式系数
def calculate_coefficients(q0, qf, T):
    a0 = q0
    a1 = np.zeros_like(q0)
    a2 = np.zeros_like(q0)
    A = np.array([
        [T**3, T**4, T**5],
        [3*T**2, 4*T**3, 5*T**4],
        [6*T, 12*T**2, 20*T**3]
    ])

    b = np.array([
        qf - q0,
        np.zeros_like(q0),
        np.zeros_like(q0)
    ])

    a3, a4, a5 = np.linalg.solve(A, b)

    return a0, a1, a2, a3, a4, a5


# 五次插值获得期望位置，速度，加速度
def quintic_interpolation(coefficients, t):
    a0, a1, a2, a3, a4, a5 = coefficients

    position = (
        a0 + a1*t + a2*t**2
        + a3*t**3 + a4*t**4 + a5*t**5
    )

    velocity = (
        a1 + 2*a2*t + 3*a3*t**2
        + 4*a4*t**3 + 5*a5*t**4
    )

    acceleration = (
        2*a2 + 6*a3*t
        + 12*a4*t**2 + 20*a5*t**3
    )
    return position, velocity, acceleration



FIELDS = ("planned_time actual_time joint target pid_u sent actual error "
          "target_velocity target_acceleration phase").split()


def read_pose(robot):
    return {k: float(v) for k, v in robot.get_observation().items()
            if k.endswith(".pos")}


def joint_vector(pose, joints):
    return np.array([pose[j] for j in joints], dtype=float)


def wait_until(deadline):
    time.sleep(max(0.0, deadline - time.perf_counter()))


def send_position(robot, action, joints, position, task, u=None):
    """统一的指令出口：保留最小的命令范围检查，不裁剪实验结果。"""
    position = np.asarray(position, dtype=float)
    if (not np.isfinite(position).all()
            or np.any(position < task["command_min"])
            or np.any(position > task["command_max"])):
        raise RuntimeError(f"指令超出本次已确认实验范围：{position}")
    if u is not None and np.any(np.abs(u) > task["max_compensation"]):
        raise RuntimeError(f"补偿超过本次实验上限：{u}，该次实验中止")
    action.update(zip(joints, position.tolist()))
    return robot.send_action(action)


def move_to_start(robot, task, action):
    """使用已有五次插值缓慢恢复固定实验起点，不使用外环补偿。"""
    joints = task["joints"]
    q0 = joint_vector(read_pose(robot), joints)
    q_start = np.array(task["start"], dtype=float)
    T, dt = task["reset_duration"], task["period"]
    coeff = calculate_coefficients(q0, q_start, T)
    start = time.perf_counter()
    for t in np.linspace(0, T, round(T / dt) + 1):
        wait_until(start + t)
        pos, _, _ = quintic_interpolation(coeff, t)
        send_position(robot, action, joints, pos, task)
    time.sleep(task["reset_hold"])
    pose = read_pose(robot)
    error = q_start - joint_vector(pose, joints)
    print("恢复后实际起点：", joint_vector(pose, joints))
    print("起点误差：", error)
    if not np.isfinite(error).all() or np.any(np.abs(error) > task["start_tolerance"]):
        raise RuntimeError("实际起点未达到实验允许误差，请检查姿态后重试")
    return pose


def check_reference(pose, reference, task):
    """非实验关节不主动改变，只核对与首次实验的姿态是否接近。"""
    for name, value in reference.items():
        tol = task["gripper_tolerance"] if name == "gripper.pos" else task["other_joint_tolerance"]
        if name not in pose or not math.isfinite(pose[name]) or abs(pose[name] - value) > tol:
            raise RuntimeError(f"{name} 与参考姿态不一致，请恢复相同实验姿态")


def capture(robot, args, gains, task):
    joints = task["joints"]
    q_start = np.array(task["start"], dtype=float)
    q_goal = np.array(task["goal"], dtype=float)
    T, dt, hold = task["duration"], task["period"], task["hold"]
    pose = read_pose(robot)
    action = pose.copy()
    print("当前姿态：", pose)
    print("固定任务：", q_start, "->", q_goal)
    print("控制方式：", args.mode, gains)
    print("复位与实验指令范围：", task["command_min"], task["command_max"])
    print("补偿上限：", task["max_compensation"], "deg")
    if input("确认实际限位、姿态和运动空间后输入 y：").strip().lower() != "y":
        return None

    # 同一个 task / conditions 的非实验关节参考姿态首次自动保存。
    import hashlib
    ref_key = hashlib.sha256(json.dumps(
        [task["task_id"], args.conditions], ensure_ascii=False
    ).encode()).hexdigest()[:16]
    ref_path = ROOT / "data" / "references" / (ref_key + ".json")
    other = {k: v for k, v in pose.items() if k not in joints}
    if ref_path.exists():
        reference = json.loads(ref_path.read_text())
        check_reference(pose, reference, task)
    else:
        reference = other

    # 复位前后不主动移动非实验关节。
    initial = move_to_start(robot, task, action)
    check_reference(initial, reference, task)
    if not ref_path.exists():
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2))

    coeff = calculate_coefficients(q_start, q_goal, T)
    controllers = [IncrementalPID(gains["Kp"], gains["Ki"], gains["Kd"])
                   for _ in joints]
    now = datetime.now().astimezone()
    run = f"{args.mode}_run_{now:%Y%m%d_%H%M%S_%f}"
    base = ROOT / "data" / args.mode
    csv_path = base / "csv" / (run + ".csv")
    meta_path = base / "metadata" / run / "metadata.json"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=False)

    motion_steps = round(T / dt)
    hold_steps = round(hold / dt)
    meta = dict(
        run_id=run, date=now.isoformat(), control=args.mode, **gains,
        task_id=task["task_id"], initial=initial,
        nominal_start=dict(zip(joints, q_start.tolist())),
        target=dict(zip(joints, q_goal.tolist())),
        reference_pose=reference, duration=T, period=dt, hold=hold,
        task_config=task, joints=joints, conditions=args.conditions,
        notes=args.notes, unit="degree", protocol="quintic_fixed_read_before_send_v2",
        robot_id="so101_follower_v2", status="running",
        expected_rows=(motion_steps + hold_steps + 1) * len(joints)
    )
    def save_meta():
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False))

    save_meta()
    rows = []
    with csv_path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        try:
            start = time.perf_counter()
            for i in range(motion_steps + hold_steps + 1):
                t = i * dt
                wait_until(start + t)
                phase = "motion" if i <= motion_steps else "hold"
                pos, vel, acc = quintic_interpolation(coeff, min(t, T))

                # 三种方法都先读取反馈再下发指令。
                obs = read_pose(robot)
                actual = joint_vector(obs, joints)
                actual_time = time.perf_counter() - start
                error = pos - actual
                if not np.isfinite(error).all():
                    raise RuntimeError("反馈无效")
                u = np.zeros_like(pos)
                if args.mode != "baseline":
                    u = np.array([pid.update(p, a)
                                  for pid, p, a in zip(controllers, pos, actual)])
                sent = send_position(robot, action, joints, pos + u, task, u)

                for j, name in enumerate(joints):
                    rows.append([t, actual_time, name, pos[j], u[j], sent[name],
                                 actual[j], error[j], vel[j], acc[j], phase])

            meta["status"] = "completed"
        except BaseException as exc:
            meta["status"] = "aborted"
            meta["abort_reason"] = str(exc) or type(exc).__name__
            raise
        finally:
            writer.writerows(rows)
            meta["actual_rows"] = len(rows)
            save_meta()
            print("原始数据：", csv_path)

    return meta, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "pd", "pid"])
    parser.add_argument("--conditions", required=True, help="相同实验条件使用完全相同的文本")
    parser.add_argument("--notes", default="")
    parser.add_argument("--task", default="config/task.json",
                        help="项目根目录下的任务 JSON 路径")
    parser.add_argument("--preview", action="store_true",
                        help="仅计算理想轨迹，不连接机械臂")
    args = parser.parse_args()
    gains = json.loads((ROOT / "config/controllers.json").read_text())[args.mode]
    task = json.loads((ROOT / args.task).read_text())
    if not args.conditions.strip():
        parser.error("请填写实验条件")
    if set(gains) != {"Kp", "Ki", "Kd"} or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0
        for v in gains.values()
    ):
        parser.error("控制器参数无效")
    if args.mode == "baseline" and any(gains.values()):
        parser.error("Baseline 增益必须全为零")
    if args.mode == "pd" and gains["Ki"] != 0:
        parser.error("PD 的 Ki 必须为零")
    if args.mode == "pid" and gains["Ki"] == 0:
        parser.error("PID 实验应包含积分系数")

    # 数组维度取决于实际控制关节数，不再写死为两个。
    joints = task["joints"]
    n = len(joints)
    if n < 1 or len(set(joints)) != n or "gripper.pos" in joints:
        parser.error("运动关节列表必须非空、无重复，且不含夹爪")
    for key in ("start", "goal", "command_min", "command_max"):
        v = np.asarray(task[key], dtype=float)
        if v.shape != (n,) or not np.isfinite(v).all():
            parser.error(f"{key} 必须包含 {n} 个有限数值")
    if any(not math.isfinite(task[k]) or task[k] <= 0
           for k in ("duration", "period", "hold", "reset_duration")):
        parser.error("时间参数必须为正")
    for k in ("duration", "hold", "reset_duration"):
        steps = task[k] / task["period"]
        if not math.isclose(steps, round(steps), abs_tol=1e-8):
            parser.error(f"{k} 必须为采样周期的整数倍")
    if np.any(np.asarray(task["command_min"]) >= np.asarray(task["command_max"])):
        parser.error("实验指令区间配置不正确")

    if args.preview:
        q0, qf = np.asarray(task["start"]), np.asarray(task["goal"])
        T, dt = task["duration"], task["period"]
        coeff = calculate_coefficients(q0, qf, T)
        times = np.linspace(0, T, round(T/dt)+1)
        P = np.array([quintic_interpolation(coeff, t)[0] for t in times])
        print("任务：", task["task_id"], "模式：", args.mode, gains)
        for j, a, b in zip(joints, q0, qf):
            print(f"{j}: {a:.3f} -> {b:.3f} deg")
        print("位置矩阵维度：", P.shape)
        print("理论峰值速度：", 1.875*np.abs(qf-q0)/T)
        print("理论峰值加速度：", 10/np.sqrt(3)*np.abs(qf-q0)/T**2)
        print("预期总记录数：", (round((T+task["hold"])/dt)+1)*n)
        print("仅离线轨迹预览，未连接机械臂、未下发指令。")
        return

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    config = SO101FollowerConfig(port="/dev/so101_follower",
                                 id="so101_follower_v2", use_degrees=True)
    robot = SO101Follower(config)
    try:
        robot.connect(calibrate=False)
        if not config.use_degrees or not robot.is_calibrated:
            raise RuntimeError("请检查角度模式和校准")
        result = capture(robot, args, gains, task)
    finally:
        if robot.is_connected:
            robot.disconnect()
    if result:
        report(ROOT, *result)


if __name__ == "__main__":
    main()
