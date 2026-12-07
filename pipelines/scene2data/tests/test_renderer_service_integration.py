import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
COLLECT_GROUP = REPO_ROOT / "pipelines/scene2data/runtime/collect_group.sh"
SCENE = REPO_ROOT / "pipelines/scene2data/runtime/utils/scene.sh"
RUN_ATTEMPT = REPO_ROOT / "pipelines/scene2data/runtime/utils/run_attempt.sh"
CONTAINER = REPO_ROOT / "pipelines/scene2data/runtime/utils/container.sh"


class RendererServiceIntegrationTests(unittest.TestCase):
    def service_branch(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        return text[text.index("start_renderer_service_session"):]

    def test_service_mode_uses_client_and_bridge(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn("renderer_service/client.py", text)
        self.assertIn("renderer_bridge.sh", text)
        self.assertIn("session_id", text)
        self.assertIn("renderer_service_failure_state", text)

    def test_service_mode_does_not_start_sidecar(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertNotIn("renderer_sidecar.sh", text)
        self.assertIn("start_renderer_service_session", text)
        self.assertIn("--lidar-pose-port", text)
        self.assertIn("--lidar-cloud-port", text)

    def test_service_mode_heartbeats_session(self):
        branch = self.service_branch()
        self.assertIn("heartbeat", branch)
        self.assertIn("RENDERER_HEARTBEAT_PID", branch)

    def test_service_mode_closes_session_in_cleanup(self):
        branch = self.service_branch()
        self.assertIn("stop_renderer_service_session", branch)
        self.assertIn('client.py" close', branch)

    def test_service_failure_detects_bridge_exit(self):
        branch = self.service_branch()
        self.assertIn("bridge.exit", branch)
        self.assertIn("renderer_service_failure_state", branch)

    def test_scene_ensures_service_and_skips_supervisor(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn('renderer_service.sh" ensure', text)
        self.assertNotIn("renderer_sidecar.sh", text)
        self.assertNotIn("RENDERER_SUPERVISOR_PID", text)
        for assignment in (
            "ZW_RENDERER_SERVICE_URL='$RENDERER_SERVICE_URL'",
            "ZW_RENDERER_SERVICE_CONTAINER='$RENDERER_SERVICE_CONTAINER'",
            "ZW_RENDERER_NETWORK='$RENDERER_NETWORK'",
        ):
            self.assertIn(assignment, text)

    def test_run_attempt_ensures_service_and_writes_attempt_env(self):
        text = RUN_ATTEMPT.read_text(encoding="utf-8")
        self.assertIn('renderer_service.sh" ensure', text)
        self.assertIn("ZW_RENDERER_DATASETS_DIR", text)
        self.assertNotIn("renderer_sidecar.sh", text)
        for variable in (
            "ZW_RENDERER_SERVICE_URL",
            "ZW_RENDERER_SERVICE_CONTAINER",
            "ZW_RENDERER_NETWORK",
        ):
            self.assertIn(variable, text)

    def test_container_uses_shared_network_in_service_mode(self):
        text = CONTAINER.read_text(encoding="utf-8")
        self.assertIn('--network "$RENDERER_NETWORK"', text)
        self.assertNotIn("--net=host", text)
        self.assertNotIn("--network bridge", text)
