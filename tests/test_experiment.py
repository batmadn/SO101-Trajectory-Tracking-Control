import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/mult"))
import experiment as exp
from reports import summary


class FakeRobot:
    def get_observation(self):
        return dict.fromkeys(exp.JOINTS, 0.0)

    def send_action(self, action):
        return action


class ExperimentTest(unittest.TestCase):
    def test_offline(self):
        config = json.loads((exp.ROOT / "config/controllers.json").read_text())
        with TemporaryDirectory() as tmp, patch.object(exp, "ROOT", Path(tmp)), \
                patch("builtins.input", return_value="y"), patch("time.sleep"):
            for mode, condition in [("baseline", "a"), ("baseline", "a"), ("pd", "a"), ("pid", "b")]:
                args = SimpleNamespace(mode=mode, delta=[1, 2], conditions=condition, notes="")
                # 仅验证 PID 输出路径，零增益替身不写入项目配置。
                gains = config["baseline" if mode == "pid" else mode]
                meta, rows = exp.capture(FakeRobot(), args, gains)
                exp.report(exp.ROOT, meta, rows)
                path = exp.ROOT / "data" / mode / "csv" / (meta["run_id"] + ".csv")
                with path.open() as f:
                    saved = list(csv.DictReader(f))
                self.assertEqual(len(saved), 122)
                self.assertAlmostEqual(float(saved[-1]["error"]), 2)
                if mode == "baseline":
                    self.assertTrue(all(float(r["pid_u"]) == 0 for r in saved))
                if mode == "pd":
                    self.assertAlmostEqual(float(saved[-1]["sent"]), 2 + float(saved[-1]["pid_u"]))
                    self.assertGreater(float(saved[-1]["pid_u"]), 0)
            self.assertEqual(len(list(exp.ROOT.rglob("*.png"))), 16)
            stats = list(summary(exp.ROOT))
            self.assertEqual(len(stats), 6)
            for row in stats:
                if row["control"] == "baseline":
                    self.assertEqual(row["metrics"]["RMSE"]["std"], 0)
                elif row["control"] == "pd":
                    self.assertEqual(row["rmse_improvement_percent"], 0)
                else:
                    self.assertIsNone(row["rmse_improvement_percent"])
