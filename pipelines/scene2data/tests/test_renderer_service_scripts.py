import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_SCRIPT = REPO_ROOT / "pipelines/scene2data/runtime/utils/renderer_service.sh"

FAKE_DOCKER = r"""#!/bin/bash
set -u
state="$FAKE_DOCKER_STATE"
mkdir -p "$state"
printf 'docker %s\n' "$*" >> "$state/calls"
cmd="${1:-}"
shift || true
case "$cmd" in
  network)
    sub="${1:-}"
    case "$sub" in
      inspect)
        [ -f "$state/network_exists" ] && exit 0 || exit 1
        ;;
      create)
        touch "$state/network_exists"
        exit 0
        ;;
    esac
    exit 0
    ;;
  image)
    echo "sha256:fake"
    exit 0
    ;;
  inspect)
    case "$*" in
      *State.Running*)
        cat "$state/running" 2>/dev/null || echo false
        ;;
      *Config.Labels*)
        key=$(printf '%s' "$*" | sed -n 's/.*Config\.Labels "\([^"]*\)".*/\1/p')
        grep -F "$key=" "$state/labels" 2>/dev/null | tail -n 1 | cut -d= -f2-
        ;;
      *)
        echo false
        ;;
    esac
    exit 0
    ;;
  run)
    : > "$state/labels"
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "--label" ]; then
        printf '%s\n' "$arg" >> "$state/labels"
      fi
      prev="$arg"
    done
    touch "$state/container_exists"
    echo true > "$state/running"
    exit 0
    ;;
  exec)
    exit 0
    ;;
  rm)
    rm -f "$state/container_exists"
    echo false > "$state/running"
    exit 0
    ;;
  *)
    exit 0
    ;;
esac
"""


class RendererServiceScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.docker_stub = self.root / "docker"
        self.docker_stub.write_text(FAKE_DOCKER, encoding="utf-8")
        self.docker_stub.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def run_service(self, action, env=None):
        full_env = os.environ.copy()
        full_env.update({
            "DOCKER_BIN": str(self.docker_stub),
            "FAKE_DOCKER_STATE": str(self.state),
            "ZW_RENDERER_LOG_DIR": str(self.root / "logs"),
            "ZW_RENDERER_SERVICE_CONTAINER": "zero-foundry-robokit-service",
            "ZW_RENDERER_NETWORK": "zero-foundry-render",
            "ZW_RENDERER_SERVICE_PORT": "8080",
            "ZW_RENDERER_SERVICE_MAX_SESSIONS": "2",
        })
        full_env.update(env or {})
        return subprocess.run(
            ["bash", str(SERVICE_SCRIPT), action],
            env=full_env, capture_output=True, text=True,
        )

    def calls(self):
        path = self.state / "calls"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def test_help(self):
        result = subprocess.run(
            ["bash", str(SERVICE_SCRIPT), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ensure", result.stdout)

    def test_ensure_creates_network_and_container(self):
        result = self.run_service("ensure")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("network create zero-foundry-render", self.calls())
        self.assertIn("--entrypoint /usr/bin/python3", self.calls())
        self.assertIn("/opt/zerofoundry/service.py", self.calls())
        self.assertIn("--network zero-foundry-render", self.calls())
        self.assertIn("--max-sessions 2", self.calls())
        self.assertIn("-e PYTHONDONTWRITEBYTECODE=1", self.calls())
        self.assertIn("-e NVIDIA_DRIVER_CAPABILITIES=all", self.calls())

    def test_ensure_reuses_running_container(self):
        first = self.run_service("ensure")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.run_service("ensure")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.calls().count("docker run"), 1)

    def test_ensure_rebuilds_when_max_sessions_changes(self):
        first = self.run_service("ensure")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.run_service(
            "ensure", {"ZW_RENDERER_SERVICE_MAX_SESSIONS": "3"})
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.calls().count("docker run"), 2)
        self.assertIn("--max-sessions 3", self.calls())

    def test_ensure_rebuilds_when_datasets_change(self):
        first = self.run_service("ensure")
        self.assertEqual(first.returncode, 0, first.stderr)
        other_datasets = self.root / "other_datasets"
        second = self.run_service(
            "ensure", {"ZW_RENDERER_DATASETS_DIR": str(other_datasets)})
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.calls().count("docker run"), 2)

    def test_ensure_restarts_stopped_container(self):
        (self.state / "container_exists").touch()
        (self.state / "running").write_text("false\n", encoding="utf-8")
        result = self.run_service("ensure")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("rm -f zero-foundry-robokit-service", self.calls())
        self.assertEqual(self.calls().count("docker run"), 1)

    def test_ensure_mounts_gsplat_params(self):
        params = self.root / "gsplat_params.yaml"
        params.write_text("render:\n  publish_rate: 30.0\n", encoding="utf-8")
        result = self.run_service(
            "ensure", {"ZW_GSPLAT_PARAMS": str(params)})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "-v %s:/opt/gsplat-render/config/params.yaml:ro" % params,
            self.calls(),
        )
        labels = (self.state / "labels").read_text(encoding="utf-8")
        self.assertIn("zero-foundry.renderer.gsplat-params=", labels)

    def test_ensure_rebuilds_when_gsplat_params_change(self):
        first_params = self.root / "first.yaml"
        first_params.write_text("render:\n  publish_rate: 30.0\n",
                                encoding="utf-8")
        first = self.run_service(
            "ensure", {"ZW_GSPLAT_PARAMS": str(first_params)})
        self.assertEqual(first.returncode, 0, first.stderr)
        second_params = self.root / "second.yaml"
        second_params.write_text("render:\n  publish_rate: 30.0\n# changed\n",
                                 encoding="utf-8")
        second = self.run_service(
            "ensure", {"ZW_GSPLAT_PARAMS": str(second_params)})
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.calls().count("docker run"), 2)

    def test_stop_removes_service_container(self):
        result = self.run_service("stop")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("rm -f zero-foundry-robokit-service", self.calls())

    def test_status_reports_running(self):
        (self.state / "running").write_text("true\n", encoding="utf-8")
        result = self.run_service("status")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("running", result.stdout)

    def test_status_reports_absent(self):
        result = self.run_service("status")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("absent", result.stdout)
