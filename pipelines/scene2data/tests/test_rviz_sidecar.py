import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SIDECAR = REPO_ROOT / "pipelines/scene2data/runtime/utils/rviz_sidecar.sh"

FAKE_DOCKER = r"""#!/bin/bash
set -u
state="$FAKE_DOCKER_STATE"
mkdir -p "$state"
printf 'docker %s\n' "$*" >> "$state/calls"
cmd="${1:-}"
shift || true
case "$cmd" in
  run)
    printf '%s\n' "$*" > "$state/run_args"
    echo true > "$state/running"
    exit 0
    ;;
  inspect)
    cat "$state/running" 2>/dev/null || echo false
    exit 0
    ;;
  rm)
    echo false > "$state/running"
    exit 0
    ;;
  logs)
    echo "fake rviz logs"
    exit 0
    ;;
esac
exit 0
"""

FAKE_XHOST = r"""#!/bin/bash
state="$FAKE_DOCKER_STATE"
mkdir -p "$state"
printf 'xhost %s\n' "$*" >> "$state/xhost_calls"
exit 0
"""


class RvizSidecarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.docker = self.root / "docker"
        self.docker.write_text(FAKE_DOCKER, encoding="utf-8")
        self.docker.chmod(0o755)
        self.xhost = self.root / "xhost"
        self.xhost.write_text(FAKE_XHOST, encoding="utf-8")
        self.xhost.chmod(0o755)

        self.repo = self.root / "repo"
        self.super = (
            self.repo / "pipelines/scene2data/vendor/SUPER")
        (self.super / "devel").mkdir(parents=True)
        (self.super / "devel" / "setup.bash").write_text("")
        self.rviz_config = (
            self.super / "src/super_planner/rviz/collect.rviz")
        self.rviz_config.parent.mkdir(parents=True)
        self.rviz_config.write_text("")

        self.master = socket.socket()
        self.master.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.master.bind(("127.0.0.1", 0))
        self.master.listen(1)
        self.master_port = self.master.getsockname()[1]

    def tearDown(self):
        self.master.close()
        self.tmp.cleanup()

    def run_sidecar(self, *args):
        env = os.environ.copy()
        env.update({
            "DOCKER_BIN": str(self.docker),
            "XHOST_BIN": str(self.xhost),
            "FAKE_DOCKER_STATE": str(self.state),
            "RVIZ_ROS_IP": "127.0.0.1",
        })
        return subprocess.run(
            ["bash", str(SIDECAR), *args],
            env=env, capture_output=True, text=True,
        )

    def start_args(self, **overrides):
        values = {
            "name": "rviz-test",
            "ros_master_uri": "http://127.0.0.1:%d" % self.master_port,
            "rviz_config": str(self.rviz_config),
            "repo_root": str(self.repo),
            "image": "zero-foundry:scene2data",
            "display": ":1",
            "timeout": "5",
        }
        values.update(overrides)
        return [
            "start",
            "--name", values["name"],
            "--ros-master-uri", values["ros_master_uri"],
            "--rviz-config", values["rviz_config"],
            "--repo-root", values["repo_root"],
            "--image", values["image"],
            "--display", values["display"],
            "--timeout", values["timeout"],
        ]

    def calls(self):
        path = self.state / "calls"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def xhost_calls(self):
        path = self.state / "xhost_calls"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def test_start_waits_for_master_and_runs_host_network_rviz(self):
        result = self.run_sidecar(*self.start_args())
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertIn("docker run", calls)
        self.assertIn("--net=host", calls)
        self.assertIn("DISPLAY=:1", calls)
        self.assertIn(
            "ROS_MASTER_URI=http://127.0.0.1:%d" % self.master_port, calls)
        self.assertIn("ROS_IP=127.0.0.1", calls)
        self.assertIn("/tmp/.X11-unix:/tmp/.X11-unix", calls)
        self.assertIn(
            "rviz -d /workspace/ZeroFoundry/pipelines/scene2data/"
            "vendor/SUPER/src/super_planner/rviz/collect.rviz", calls)
        self.assertIn("xhost +local:", self.xhost_calls())

    def test_start_fails_when_master_never_opens(self):
        result = self.run_sidecar(*self.start_args(
            ros_master_uri="http://127.0.0.1:1", timeout="1"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ROS master", result.stderr)

    def test_start_requires_display(self):
        result = self.run_sidecar(*self.start_args(display=""))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("DISPLAY", result.stderr)

    def test_start_requires_super_overlay(self):
        (self.super / "devel" / "setup.bash").unlink()
        result = self.run_sidecar(*self.start_args())
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SUPER", result.stderr)

    def test_start_accepts_container_symlink_overlay(self):
        setup = self.super / "devel" / "setup.bash"
        setup.unlink()
        setup.symlink_to(
            "/workspace/ZeroFoundry/pipelines/scene2data/vendor/SUPER/"
            "devel/setup.bash")
        result = self.run_sidecar(*self.start_args())
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stop_removes_container(self):
        result = self.run_sidecar("stop", "--name", "rviz-test")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("docker rm -f rviz-test", self.calls())

    def test_status_reports_running_and_absent(self):
        absent = self.run_sidecar("status", "--name", "rviz-test")
        self.assertEqual(absent.returncode, 1)
        self.assertIn("absent", absent.stdout)

        started = self.run_sidecar(*self.start_args())
        self.assertEqual(started.returncode, 0, started.stderr)
        running = self.run_sidecar("status", "--name", "rviz-test")
        self.assertEqual(running.returncode, 0)
        self.assertIn("running", running.stdout)
