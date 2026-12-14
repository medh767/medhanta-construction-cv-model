"""scripts/pull_results.sh against a fake GPU-box tree (re-check B1: stale markers must not mask alerts)."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "pull_results.sh"


@unittest.skipUnless(shutil.which("rsync") and shutil.which("bash"), "needs rsync and bash")
class TestPullResults(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp())
        self.ws = self.td / "ws"
        self.dest = self.td / "dest"
        for f in ["runs/HEARTBEAT", "runs/STAGE", "runs/run_large.log", "runs/.stages/go.done",
                  "runs/final/model.pth", "runs/final/model.onnx", "runs/final/thresholds.json",
                  "runs/rfdetr_l_1024/last.ckpt", "runs/rfdetr_l_1024/checkpoint_best_total.pth",
                  "runs/teacher_helmet/last.ckpt", "runs/teacher_helmet/thresholds.json",
                  "runs/audit/sheets/a__b.jpg", "eaacs-ppe/data/split_map.json", "eaacs-ppe/data/coco/a.json",
                  "eaacs-ppe/data/clean/train/_annotations.coco.json", "eaacs-ppe/data/clean/train/img.jpg",
                  "eaacs-ppe/data/raw/x/img.jpg", "eaacs-ppe/data/noise/gloves/report.json"]:
            p = self.ws / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        (self.ws / "runs/STAGE").write_text("go\n")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def pull(self):
        env = dict(os.environ, REMOTE_WS=str(self.ws), MIN_FREE_GB="0")
        env.pop("ALERT_CMD", None)
        r = subprocess.run(["bash", str(SCRIPT), "--local", "22", "run1", str(self.dest)], env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        alert = self.dest / "run1" / "ALERT"
        return alert.read_text() if alert.exists() else ""

    def files(self):
        root = self.dest / "run1"
        return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}

    def test_filters(self):
        self.pull()
        got = self.files()
        for f in ["runs/HEARTBEAT", "runs/.stages/go.done", "runs/final/model.pth", "runs/final/model.onnx",
                  "runs/audit/sheets/a__b.jpg", "runs/rfdetr_l_1024/last.ckpt", "data/split_map.json",
                  "data/coco/a.json", "data/clean/train/_annotations.coco.json", "data/noise/gloves/report.json"]:
            self.assertIn(f, got)
        for f in ["data/clean/train/img.jpg", "data/raw/x/img.jpg", "runs/teacher_helmet/last.ckpt",
                  "runs/rfdetr_l_1024/checkpoint_best_total.pth"]:
            self.assertNotIn(f, got)

    def test_removed_marker_does_not_mask_later_alerts(self):
        ready = self.ws / "runs/PREFLIGHT_READY"
        ready.write_text("Preflight passed\n")
        self.assertIn("GO GATE", self.pull())
        # GO given: the box deletes PREFLIGHT_READY, later it waits at the noise gate
        ready.unlink()
        (self.ws / "runs/NOISE_DECISION_NEEDED").write_text("{}")
        alert = self.pull()
        self.assertNotIn("GO GATE", alert)
        self.assertIn("noise check", alert)
        self.assertFalse((self.dest / "run1/runs/PREFLIGHT_READY").exists())

    def test_old_failure_cleared_and_stale_heartbeat_seen(self):
        failed = self.ws / "runs/RUN_FAILED"
        failed.write_text("stage=large code=1\n")
        self.assertIn("RUN FAILED", self.pull())
        failed.unlink()  # restarted on the box; then the run hangs: heartbeat 2 h old
        old = 1_000_000_000
        for f in ("HEARTBEAT", "run_large.log"):
            os.utime(self.ws / "runs" / f, (old, old))
        alert = self.pull()
        self.assertNotIn("RUN FAILED", alert)
        self.assertIn("STALE", alert)


if __name__ == "__main__":
    unittest.main()
