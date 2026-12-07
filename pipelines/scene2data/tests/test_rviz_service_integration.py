import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCENE = REPO_ROOT / "pipelines/scene2data/runtime/utils/scene.sh"
COLLECT_GROUP = REPO_ROOT / "pipelines/scene2data/runtime/collect_group.sh"
RUN_COLLECT = REPO_ROOT / "pipelines/scene2data/scripts/run_collect.sh"


class RvizServiceIntegrationTests(unittest.TestCase):
    def test_service_rviz_uses_external_sidecar(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn("RVIZ_EXTERNAL=1", text)
        self.assertIn('CONTAINER_VIS_MODE="off"', text)
        self.assertIn('rviz_sidecar.sh" start', text)
        self.assertIn('--ros-master-uri "http://$CONTAINER_IP:11311"', text)
        self.assertIn("ZW_ROS_IP='${CONTAINER_IP:-}'", text)
        self.assertIn('rviz_sidecar.sh" stop', text)

    def test_run_collect_help_mentions_external_rviz(self):
        text = SCENE.read_text(encoding="utf-8")
        self.assertIn("host-network RViz sidecar", text)

    def test_collect_group_uses_runtime_ros_ip(self):
        text = COLLECT_GROUP.read_text(encoding="utf-8")
        self.assertIn('export ROS_IP="${ZW_ROS_IP:-127.0.0.1}"', text)
        self.assertNotIn("run_rviz.sh", text)
