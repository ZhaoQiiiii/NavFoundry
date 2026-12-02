"""Synthetic/local contract tests; never post production human reviews."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import patch
from common.storage.local import sha256
from drone_pipeline.multisource.generated_video import validate_sources, save_human_review, inspect_video, SKIPPED


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.video = self.folder / "fake.mp4"
        self.video.write_bytes(b"synthetic test only")
        self.row = {"sample_id": "synthetic_only", "generation_id": "test_gen", "video_prompt": "test",
            "path": str(self.video), "sha256": sha256(self.video),
            "ai_review": {"generation_id": "test_gen", "video_sha256": sha256(self.video),
                "reviewer_type": "ai", "full_video_watched": False, "recommendation": "needs_review",
                "observations": ["synthetic"], "frame_indices": list(range(16))}}
        self.config = {"root": str(self.folder / "output"), "inputs": [self.row]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_source(self):
        self.assertEqual(len(validate_sources(self.config)), 1)

    def test_hash_mismatch_is_blocked(self):
        self.video.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "sha256_mismatch"):
            validate_sources(self.config)

    def test_stale_review_is_blocked(self):
        self.row["ai_review"]["generation_id"] = "old"
        with self.assertRaisesRegex(ValueError, "stale_review"):
            validate_sources(self.config)

    def test_no_fake_human_or_full_video_acceptance(self):
        for key, value in (("reviewer_type", "human"), ("full_video_watched", True)):
            config = copy.deepcopy(self.config)
            config["inputs"][0]["ai_review"][key] = value
            with self.assertRaisesRegex(ValueError, "cannot_claim"):
                validate_sources(config)

    def test_duplicates_and_traversal_rejected(self):
        self.config["inputs"].append(copy.deepcopy(self.row))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_sources(self.config)
        self.config["inputs"] = [self.row]
        self.row["sample_id"] = "../outside"
        with self.assertRaisesRegex(ValueError, "invalid"):
            validate_sources(self.config)

    def test_bad_media_isolated_and_bytes_retained(self):
        self.row.update(asset_id="asset_test")
        with patch("drone_pipeline.multisource.generated_video.checked", side_effect=ValueError("bad video")):
            result = inspect_video(self.row, self.folder / "products")
        self.assertEqual(result["quality"]["status"], "rejected")
        self.assertFalse(result["training_eligible"])
        self.assertTrue((self.folder / "products" / result["media"]).is_file())

    def test_skipped_stages_not_marked_done(self):
        self.assertTrue(all(r["status"] in {"not_run", "pending"} for r in SKIPPED))
        self.assertEqual(len(SKIPPED), 6)

    def test_human_review_needs_complete_view_and_identity(self):
        with patch("drone_pipeline.multisource.generated_video.read_rows", return_value=(self.folder, [self.row])):
            with self.assertRaisesRegex(ValueError, "watch_full_video"):
                save_human_review(self.folder, "test", {"sample_id": "synthetic_only", "decision": "keep_candidate"})
            with self.assertRaisesRegex(ValueError, "reviewer_and_reason"):
                save_human_review(self.folder, "test", {"sample_id": "synthetic_only", "decision": "keep_candidate",
                    "watched_full_video": True, "reviewer": "", "reason": "test"})

    def test_human_review_appends_version_without_changing_frozen_files(self):
        run_id = str(uuid.uuid4())
        published = self.folder / "published" / run_id
        run = self.folder / "runs" / run_id
        published.mkdir(parents=True)
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"namespace": "synthetic_test",
            "dataset_name": "test_only", "endpoint": "http://127.0.0.1:1"}))
        (published / "dataset_manifest.json").write_text(json.dumps({
            "dataset_version": "synthetic_review", "job_name": "synthetic_parent", "code_sha256": "a" * 64}))
        (published / "samples.jsonl").write_text(json.dumps(self.row) + "\n")
        (published / "code_bundle.zip").write_bytes(b"synthetic code bundle for URI validation")
        before = {p.name: sha256(p) for p in published.iterdir()}
        payload = {"sample_id": "synthetic_only", "decision": "needs_review",
            "watched_full_video": True, "reviewer": "synthetic test", "reason": "not a real review"}
        with patch("drone_pipeline.multisource.generated_video.Outbox") as box:
            box.return_value.drain.return_value = {"pending": 2}
            a = save_human_review(self.folder, run_id, payload)
            b = save_human_review(self.folder, run_id, payload)
        self.assertNotEqual(a["review"]["review_id"], b["review"]["review_id"])
        self.assertEqual(before, {p.name: sha256(p) for p in published.iterdir()})
        self.assertFalse(a["review"]["training_eligible"])
        self.assertFalse(a["review"]["identity_verified"])
        self.assertEqual(len(list((self.folder / "reviews" / run_id).glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
