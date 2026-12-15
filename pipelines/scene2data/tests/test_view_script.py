import os
import select
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEW_SCRIPT = ROOT / "scripts" / "view.sh"


class ViewScriptTests(unittest.TestCase):
    def run_view(self, *arguments, env=None):
        return subprocess.run(
            ["bash", str(VIEW_SCRIPT), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )

    def fake_ssh(self, root):
        bin_dir = root / "bin"
        bin_dir.mkdir()
        call_marker = root / "ssh-called"
        script = bin_dir / "ssh"
        script.write_text(
            "#!/bin/sh\n"
            "touch %s\n"
            "exit 0\n" % call_marker,
            encoding="utf-8",
        )
        script.chmod(0o755)
        environment = os.environ.copy()
        environment["PATH"] = str(bin_dir) + ":" + environment["PATH"]
        return environment, call_marker

    def read_until(self, stream, token, timeout=15):
        deadline = time.time() + timeout
        lines = []
        while time.time() < deadline:
            ready, _writable, _errors = select.select(
                [stream], [], [], max(0.1, deadline - time.time()))
            if not ready:
                continue
            line = stream.readline()
            if not line:
                break
            lines.append(line)
            if token in line:
                return "".join(lines)
        self.fail("未等到 %r；输出: %s" % (token, "".join(lines)))

    def test_help_documents_only_two_mode_switches(self):
        result = self.run_view("--help")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--remote", result.stdout)
        self.assertIn("--local", result.stdout)
        self.assertNotIn("--host", result.stdout)
        self.assertIn('REMOTE_HOST="2a100"', result.stdout)

    def test_remote_and_local_conflict(self):
        result = self.run_view("--remote", "--local")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("互斥", result.stderr)

    def test_host_is_removed(self):
        result = self.run_view("--host", "2a100")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("未知参数", result.stderr)

    def test_remote_dry_run_uses_internal_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "collected" / "InteriorGS"
            dataset.mkdir(parents=True)
            (dataset / "index.html").write_text("preview", encoding="utf-8")
            source = root / "InteriorGS"
            source.mkdir()
            env, _marker = self.fake_ssh(root)
            env["VIEW_REMOTE_HOST"] = "must-not-be-used"

            result = self.run_view(
                "--remote",
                "--config", "pipelines/scene2data/configs/zerowam.yaml",
                "--dataset-dir", "/inno/datasets/collected/InteriorGS",
                "--source-dir", "/inno/datasets/InteriorGS",
                "--port", "8123",
                "--dry-run",
                env=env,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode: remote", result.stdout)
            self.assertIn("host: 2a100", result.stdout)
            self.assertNotIn("must-not-be-used", result.stdout)
            self.assertIn(
                "http://127.0.0.1:8123/collected/InteriorGS/index.html",
                result.stdout,
            )

    def test_local_dry_run_has_no_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "collected" / "InteriorGS"
            dataset.mkdir(parents=True)
            (dataset / "index.html").write_text("preview", encoding="utf-8")
            source = root / "InteriorGS"
            source.mkdir()

            result = self.run_view(
                "--local",
                "--dataset-dir", str(dataset),
                "--source-dir", str(source),
                "--dry-run",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode: local", result.stdout)
            self.assertNotIn("host:", result.stdout)

    def test_default_mode_is_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "collected" / "InteriorGS"
            dataset.mkdir(parents=True)
            (dataset / "index.html").write_text("preview", encoding="utf-8")
            source = root / "InteriorGS"
            source.mkdir()

            result = self.run_view(
                "--dataset-dir", str(dataset),
                "--source-dir", str(source),
                "--dry-run",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode: local", result.stdout)
            self.assertNotIn("host:", result.stdout)

    def test_local_mode_serves_without_ssh_and_bumps_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "collected" / "InteriorGS"
            dataset.mkdir(parents=True)
            (dataset / "index.html").write_text("preview", encoding="utf-8")
            source = root / "InteriorGS"
            source.mkdir()
            env, ssh_marker = self.fake_ssh(root)

            occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            requested_port = occupied.getsockname()[1]
            next_port = requested_port + 1
            while True:
                probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    probe.bind(("127.0.0.1", next_port))
                except OSError:
                    next_port += 1
                    probe.close()
                    continue
                probe.close()
                break

            process = subprocess.Popen(
                [
                    "bash", str(VIEW_SCRIPT),
                    "--local",
                    "--config", "pipelines/scene2data/configs/zerowam.yaml",
                    "--dataset-dir", str(dataset),
                    "--source-dir", str(source),
                    "--port", str(requested_port),
                    "--no-open",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                output = self.read_until(process.stdout, "本地预览:")
                url = "http://127.0.0.1:%d/collected/InteriorGS/index.html" % next_port
                self.assertIn(url, output)
                with urllib.request.urlopen(url, timeout=5) as response:
                    self.assertEqual(response.status, 200)
                self.assertFalse(ssh_marker.exists(), "local mode invoked ssh")
            finally:
                process.terminate()
                process.wait(timeout=10)
                process.stdout.close()
                process.stderr.close()
                occupied.close()

    def test_script_uses_preview_server_for_cors_preflight(self):
        text = VIEW_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("preview_server.py", text)
        self.assertIn("--directory", text)

    def test_dry_run_resolves_url_and_serve_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "collected" / "InteriorGS"
            dataset.mkdir(parents=True)
            (dataset / "index.html").write_text("preview", encoding="utf-8")
            source = root / "InteriorGS"
            source.mkdir()

            result = self.run_view(
                "--dataset-dir", str(dataset),
                "--source-dir", str(source),
                "--port", "8123",
                "--no-open",
                "--dry-run",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(
                "http://127.0.0.1:8123/collected/InteriorGS/index.html",
                result.stdout,
            )
            self.assertIn(str(root), result.stdout)

    def test_missing_index_fails_with_build_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_view(
                "--dataset-dir", tmp,
                "--port", "8124",
                "--no-open",
                "--dry-run",
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("index.html", result.stderr)
            self.assertIn("preview_builder.py", result.stderr)


if __name__ == "__main__":
    unittest.main()
