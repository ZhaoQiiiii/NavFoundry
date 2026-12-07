import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SIDECAR = REPO_ROOT / "pipelines/scene2data/scripts/host/renderer_sidecar.sh"

FAKE_DOCKER = r"""#!/bin/bash
set -euo pipefail
state="$FAKE_DOCKER_STATE"
cmd="${1:-}"
shift || true
case "$cmd" in
  run)
    printf '%s\n' "$*" > "$state/run_args"
    log_dir=""
    for arg in "$@"; do
      case "$arg" in
        ROBOKIT_LOG_DIR=*) log_dir="${arg#ROBOKIT_LOG_DIR=}" ;;
      esac
    done
    host_log=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "-v" ]; then
        case "$arg" in
          *":$log_dir:rw") host_log="${arg%%:*}" ;;
        esac
      fi
      prev="$arg"
    done
    if [ -n "${FAKE_DOCKER_EXIT:-}" ]; then
      printf '%s\n' "$FAKE_DOCKER_EXIT" > "$state/exit_code"
      printf 'false\n' > "$state/running"
      exit 0
    fi
    if [ -n "$host_log" ] && [ "${FAKE_DOCKER_MARKERS:-0}" = "1" ]; then
      mkdir -p "$host_log"
      printf '参数检查: ok\n' >> "$host_log/gsplat_renderer.log"
      printf 'cloud listening on 127.0.0.1:19083\n' >> "$host_log/lidar_render.log"
    fi
    printf 'true\n' > "$state/running"
    ;;
  logs)
    printf 'entrypoint error: fake\n'
    ;;
  inspect)
    case "$*" in
      *'{{.State.Running}}'*) cat "$state/running" 2>/dev/null || echo false ;;
      *'{{.State.ExitCode}}'*) cat "$state/exit_code" 2>/dev/null || echo 1 ;;
      *) echo false ;;
    esac
    ;;
  rm)
    printf 'false\n' > "$state/running"
    ;;
esac
exit 0
"""


class RendererSidecarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.fake_docker = self.root / "docker"
        self.fake_docker.write_text(FAKE_DOCKER, encoding="utf-8")
        self.fake_docker.chmod(0o755)
        self.control = self.root / "control"
        self.status = self.root / "status"
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.datasets = self.root / "datasets"
        self.datasets.mkdir()
        self.proc = None

    def tearDown(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            if self.proc.stdout is not None:
                self.proc.stdout.close()
            if self.proc.stderr is not None:
                self.proc.stderr.close()
        self.tmp.cleanup()

    def start(self, extra_env=None, ready_timeout="5"):
        env = os.environ.copy()
        env.update({
            "DOCKER_BIN": str(self.fake_docker),
            "FAKE_DOCKER_STATE": str(self.state),
            "RENDERER_SIDECAR_POLL": "0.05",
        })
        env.update(extra_env or {})
        self.proc = subprocess.Popen([
            "bash", str(SIDECAR), "supervise",
            "--container", "zero-foundry",
            "--control-dir", str(self.control),
            "--status-dir", str(self.status),
            "--datasets-dir", str(self.datasets),
            "--renderer-image", "robokit:latest",
            "--mount-map", f"/workspace/ZeroFoundry={self.repo}",
            "--ready-timeout", str(ready_timeout),
        ], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return self.proc

    def write_request(self, token="g1_c1", lidar="1",
                      log_dir="/workspace/ZeroFoundry/logs/t1",
                      ros_master_uri="http://localhost:11399"):
        self.control.mkdir(parents=True, exist_ok=True)
        (self.control / "request").write_text(
            f"token={token}\n"
            f"scene_dir=/data/scene\n"
            f"ros_master_uri={ros_master_uri}\n"
            f"ros_ip=127.0.0.1\n"
            f"lidar={lidar}\n"
            f"log_dir={log_dir}\n",
            encoding="utf-8",
        )

    def wait_for(self, path, timeout=8.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if path.exists():
                return True
            time.sleep(0.02)
        return False

    def test_help(self):
        result = subprocess.run(
            ["bash", str(SIDECAR), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("supervise", result.stdout)

    def test_requires_arguments(self):
        result = subprocess.run(
            ["bash", str(SIDECAR), "supervise"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--container", result.stderr)

    def test_request_starts_sidecar_and_reports_ready(self):
        self.write_request()
        self.start(extra_env={"FAKE_DOCKER_MARKERS": "1"})
        self.assertTrue(self.wait_for(self.control / "ready"))
        self.assertEqual((self.control / "ready").read_text().strip(),
                         "token=g1_c1")
        args = (self.state / "run_args").read_text()
        self.assertIn("--network container:zero-foundry", args)
        self.assertIn("--gpus all", args)
        self.assertIn(f"--user {os.getuid()}:{os.getgid()}", args)
        self.assertIn("-e ROS_MASTER_URI=http://localhost:11399", args)
        self.assertIn("-e ROBOKIT_LOG_DIR=/workspace/ZeroFoundry/logs/t1", args)
        self.assertIn(
            f"-v {self.repo}/logs/t1:/workspace/ZeroFoundry/logs/t1:rw", args)
        self.assertIn(f"-v {self.datasets}:{self.datasets}:ro", args)
        self.assertIn("robokit:latest both", args)
        self.assertIn("3dgs.ply", args)
        self.assertIn("mesh_surface.pcd", args)
        self.assertIn("--label zero-foundry.role=renderer-sidecar", args)
        self.assertTrue((self.repo / "logs/t1/lidar_render.log").is_file())
        self.assertFalse((self.repo / "logs/t1/lidar_renderer.log").is_symlink())

        (self.control / "stop").write_text("token=g1_c1\n", encoding="utf-8")
        self.assertTrue(self.wait_for(self.control / "stopped"))
        self.assertFalse((self.status / "gsplat.exit").exists())
        self.assertFalse((self.status / "lidar.exit").exists())

    def test_sidecar_exit_writes_status_files(self):
        self.write_request()
        self.start(extra_env={"FAKE_DOCKER_EXIT": "7"})
        self.assertTrue(self.wait_for(self.status / "gsplat.exit"))
        self.assertTrue(self.wait_for(self.status / "lidar.exit"))
        self.assertEqual((self.status / "gsplat.exit").read_text().strip(), "7")
        self.assertEqual((self.status / "lidar.exit").read_text().strip(), "7")
        self.assertFalse((self.control / "ready").exists())

    def test_lidar_disabled_runs_gsplat_only(self):
        self.write_request(lidar="0")
        self.start(extra_env={"FAKE_DOCKER_MARKERS": "1"})
        self.assertTrue(self.wait_for(self.control / "ready"))
        args = (self.state / "run_args").read_text()
        self.assertIn("robokit:latest gsplat", args)
        self.assertNotIn("robokit:latest both", args)
        (self.control / "stop").write_text("token=g1_c1\n", encoding="utf-8")
        self.assertTrue(self.wait_for(self.control / "stopped"))
        self.assertFalse((self.status / "lidar.exit").exists())

    def test_unmapped_log_dir_fails_fast(self):
        self.write_request(log_dir="/elsewhere/logs/t1")
        self.start(extra_env={"FAKE_DOCKER_MARKERS": "1"})
        self.assertTrue(self.wait_for(self.status / "gsplat.exit"))
        self.assertEqual((self.status / "gsplat.exit").read_text().strip(), "1")
        self.assertFalse((self.control / "ready").exists())

    def test_ready_ignores_previous_group_log_markers(self):
        log_dir = self.repo / "logs/t1"
        log_dir.mkdir(parents=True)
        (log_dir / "gsplat_renderer.log").write_text(
            "参数检查: old group\n", encoding="utf-8")
        (log_dir / "lidar_render.log").write_text(
            "cloud listening on 127.0.0.1:19083\n", encoding="utf-8")
        self.write_request()
        self.start(extra_env={"FAKE_DOCKER_MARKERS": "0"}, ready_timeout="1")
        self.assertTrue(self.wait_for(self.status / "gsplat.exit", timeout=5))
        self.assertFalse((self.control / "ready").exists())

    def test_unwritable_log_dir_fails_fast(self):
        log_dir = self.repo / "logs/t1"
        log_dir.mkdir(parents=True)
        log_dir.chmod(0o555)
        try:
            self.write_request()
            self.start(ready_timeout="5")
            self.assertTrue(
                self.wait_for(self.status / "gsplat.exit", timeout=2))
            self.assertEqual(
                (self.status / "gsplat.exit").read_text().strip(), "1")
            self.assertFalse((self.control / "ready").exists())
        finally:
            log_dir.chmod(0o755)

    def test_sidecar_failure_appends_container_logs(self):
        self.write_request()
        self.start(extra_env={"FAKE_DOCKER_EXIT": "7"})
        self.assertTrue(self.wait_for(self.status / "gsplat.exit"))
        log_file = self.repo / "logs/t1/gsplat_renderer.log"
        self.assertTrue(self.wait_for(log_file, timeout=5))
        self.assertIn("entrypoint error: fake", log_file.read_text())


if __name__ == "__main__":
    unittest.main()
