import csv
import matplotlib.pyplot as plt

names = []
leader = []
follower = []
x_name = []
y_errors = []
with open(
    "/home/nuke/robot_arm_project/data/all_joint_error.csv",
    "r"
) as f:

    reader = csv.reader(f)
    next(reader)

    for row in reader:

        if row[0] == "gripper.pos":
            continue

        names.append(row[0])
        leader.append(float(row[1]))
        follower.append(float(row[2]))
        x_name.append(row[0])
        y_errors.append(abs(float(row[3])))

plt.figure()

plt.plot(names, leader, marker="o", label="Leader")
plt.plot(names, follower, marker="s", label="Follower")

plt.xlabel("Joint")
plt.ylabel("Joint Angle (deg)")
plt.title("Leader and Follower Comparison")
plt.xticks(rotation=30)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure()
plt.bar(x_name, y_errors)
plt.xlabel("Joint")
plt.ylabel("Absolute Position Difference (deg)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
