"""Independent timeline tests, including real VFR encoding and full decode."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from video2data.common.storage.local import sha256
from video2data.wyl_timeline import (concat_text, encode_view, link_observation_files,
                                          source_timeline, verify_media, check_source_assets, vfr_arguments)


def samples():
    origin = 1773374985156059504
    return [{"frame_index": i, "header_ns": origin + delta,
             "over_shoulder": f"over_shoulder/frame_{i:04d}.png",
             "global_top": f"global_top/frame_{i:04d}.png", "depth": f"depth/frame_{i:04d}.npz"}
            for i, delta in enumerate([0, 1_333_000_000, 3_100_000_000])]


class SourceTimelineTests(unittest.TestCase):
    def test_vfr_capability_selects_modern_or_legacy_without_version_guessing(self):
        self.assertEqual(vfr_arguments("  -fps_mode fps_mode  set fps mode\n-vsync sync"), ["-fps_mode", "vfr"])
        self.assertEqual(vfr_arguments("-vsync sync_method  video sync method\n"), ["-vsync", "vfr"])
        with self.assertRaisesRegex(ValueError, "not_supported"):
            vfr_arguments("FFmpeg build without these capabilities")
    def test_measured_gaps_and_integer_origin(self):
        source = samples()
        original = deepcopy(source)
        rows, info = source_timeline(source)
        self.assertEqual(source, original)
        self.assertEqual([row["playback_seconds"] for row in rows], [0, 1.333, 3.1])
        self.assertEqual(info["duration_seconds"], 3.1)
        self.assertEqual(info["unique_frame_count"], 3)
        self.assertEqual(info["expected_encoded_frame_count"], 3)
        self.assertFalse(info["interpolation"])
        self.assertFalse(rows[-1]["terminal_hold"]["enabled"])

    def test_terminal_hold_is_not_an_extra_observation(self):
        source = samples()
        rows, info = source_timeline(source, source[-1]["header_ns"] + 600_000_000)
        self.assertEqual(len(rows), 3)
        self.assertEqual(info["duration_seconds"], 3.7)
        self.assertEqual(info["terminal_hold_seconds"], 0.6)
        self.assertEqual(info["expected_encoded_frame_count"], 4)
        self.assertTrue(rows[-1]["terminal_hold"]["enabled"])

    def test_invalid_source_timeline_is_not_silently_reordered(self):
        for mutation in ("duplicate", "reversal", "indices"):
            rows = samples()
            if mutation == "duplicate": rows[1]["header_ns"] = rows[0]["header_ns"]
            if mutation == "reversal": rows[2]["header_ns"] = rows[0]["header_ns"] - 1
            if mutation == "indices": rows[1]["frame_index"] = 9
            with self.assertRaises(ValueError):
                source_timeline(rows)
        with self.assertRaisesRegex(ValueError, "precedes"):
            source_timeline(samples(), samples()[-1]["header_ns"] - 1)
        with self.assertRaisesRegex(ValueError, "two_distinct"):
            source_timeline(samples()[:1])

    def test_ffconcat_records_measured_durations(self):
        with tempfile.TemporaryDirectory(prefix="wyl-timeline-") as temporary:
            output = Path(temporary)
            rows, timeline = source_timeline(samples(), samples()[-1]["header_ns"] + 600_000_000)
            (output / "over_shoulder").mkdir()
            for row in rows:
                Image.new("RGB", (64, 48)).save(output / row["over_shoulder"])
            text = concat_text(output, rows, "over_shoulder", timeline)
            self.assertIn("duration 1.333000000", text)
            self.assertIn("duration 1.767000000", text)
            self.assertIn("duration 0.600000000", text)
            self.assertEqual(text.count("\nfile "), 4)
            self.assertNotIn("duration 0.100", text)

    def test_link_only_observations_never_parent_mp4(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent, output = Path(temporary) / "parent", Path(temporary) / "new"
            parent.mkdir(); output.mkdir()
            rows = samples()[:1]
            for key in ("over_shoulder", "global_top", "depth"):
                source = parent / rows[0][key]
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(key.encode())
            (parent / "over_shoulder.mp4").write_bytes(b"immutable-parent-movie")
            parent_sha = sha256(parent / "over_shoulder.mp4")
            link_observation_files(parent, output, rows)
            self.assertFalse((output / "over_shoulder.mp4").exists())
            self.assertEqual(sha256(parent / "over_shoulder.mp4"), parent_sha)
            bad = deepcopy(rows); bad[0]["over_shoulder"] = "over_shoulder.mp4"
            with self.assertRaisesRegex(ValueError, "hardlink_refused"):
                link_observation_files(parent, output, bad)

    def test_original_source_bag_bytes_are_rechecked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag = root / "sample.bag"
            bag.write_bytes(b"original_source_bag")
            asset = {"asset_id": "bag1", "format": ".bag", "source_uri": bag.as_uri(),
                     "size": bag.stat().st_size, "sha256": sha256(bag)}
            (root / "asset_manifest.json").write_text(json.dumps({"assets": [asset]}))
            self.assertEqual(check_source_assets(root)[0]["sha256"], asset["sha256"])
            bag.write_bytes(b"corrupted_source_bag")
            with self.assertRaisesRegex(ValueError, "hash_mismatch"):
                check_source_assets(root)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe unavailable")
    def test_actual_vfr_media_preserves_seconds_not_three_frames_at_ten_fps(self):
        for hold in (0, 600_000_000):
            with self.subTest(terminal_hold_ns=hold), tempfile.TemporaryDirectory(prefix="wyl-timeline-media-") as temporary:
                output, work = Path(temporary) / "new", Path(temporary) / "work"
                output.mkdir(); work.mkdir()
                rows, timeline = source_timeline(samples(), samples()[-1]["header_ns"] + hold)
                (output / "over_shoulder").mkdir()
                for index, row in enumerate(rows):
                    Image.new("RGB", (64, 48), (index * 100, 40, 180)).save(output / row["over_shoulder"])
                # Native MPEG4 is available in the minimal local macOS build.
                # Production CLI uses H20 libx264 and microsecond time base.
                result = encode_view(output, work, rows, "over_shoulder", timeline, "test", codec="mpeg4")
                self.assertEqual(result["frames"], 3 + bool(hold))
                self.assertLess(abs(result["duration_seconds"] - timeline["duration_seconds"]), 0.0021)
                self.assertEqual(result["full_decode"], "passed")
                self.assertEqual(result["unique_observation_frames"], 3)
                self.assertGreater(result["duration_seconds"], 3)
                expected_pts = [0, 1.333, 3.1] + ([3.7] if hold else [])
                self.assertEqual(len(result["pts_seconds"]), len(expected_pts))
                for actual, expected in zip(result["pts_seconds"], expected_pts):
                    self.assertLess(abs(actual - expected), 0.0021)
                wrong = deepcopy(rows); wrong[1]["playback_seconds"] = 0.1
                with self.assertRaisesRegex(ValueError, "not_source_timeline"):
                    verify_media(output / "over_shoulder.mp4", wrong, timeline, ticks=1000)
                saved = sha256(output / "over_shoulder.mp4")
                again = encode_view(output, work, rows, "over_shoulder", timeline, "test", codec="mpeg4")
                self.assertEqual(again["frames"], result["frames"])
                self.assertEqual(saved, sha256(output / "over_shoulder.mp4"))
                checkpoint = json.loads((work / "checkpoints/over_shoulder.json").read_text())
                self.assertIn("vfr", checkpoint["command"])
                self.assertEqual(checkpoint["vfr_arguments"], vfr_arguments())
                strategy = checkpoint["media"]["input_timing_strategy"]
                if strategy == "image2_microsecond_setpts_table":
                    # Legacy image2 rate establishes an integer timebase only;
                    # an explicit source-derived PTS table is mandatory.
                    command = checkpoint["command"]
                    self.assertIn("-framerate", command)
                    self.assertEqual(command[command.index("-framerate") + 1], "1000")
                    filter_option = "-filter_script:v" if "-filter_script:v" in command else "-/filter:v"
                    self.assertIn(filter_option, command)
                    mapping = Path(command[command.index(filter_option) + 1]).read_text()
                    expected_table = ("if(lt(N,2),if(lt(N,1),0,1333),if(lt(N,3),3100,3700))" if hold
                                      else "if(lt(N,1),0,if(lt(N,2),1333,3100))")
                    self.assertEqual(mapping, "settb=expr=1/1000,setpts='" + expected_table + "'\n")
                else:
                    self.assertEqual(strategy, "ffconcat_per_file_timebase")
                    self.assertNotIn("-framerate", checkpoint["command"])
                with self.assertRaisesRegex(ValueError, "checkpoint_identity"):
                    encode_view(output, work, rows, "over_shoulder", timeline, "different", codec="mpeg4")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe unavailable")
    def test_actual_legacy_image2_pts_table_preserves_source_time(self):
        with tempfile.TemporaryDirectory(prefix="wyl-vfr-legacy-") as temporary:
            output, work = Path(temporary) / "new", Path(temporary) / "work"
            output.mkdir(); work.mkdir(); (output / "over_shoulder").mkdir()
            rows, timeline = source_timeline(samples(), samples()[-1]["header_ns"] + 600_000_000)
            for index, row in enumerate(rows):
                Image.new("RGB", (64, 48), (index * 100, 40, 180)).save(output / row["over_shoulder"])
            with patch("video2data.wyl_timeline.input_timing_strategy", return_value="image2_microsecond_setpts_table"):
                media = encode_view(output, work, rows, "over_shoulder", timeline, "legacy", codec="mpeg4")
            self.assertEqual(media["frames"], 4)
            self.assertLess(abs(media["duration_seconds"] - 3.7), 0.0021)
            self.assertEqual(media["encoding_vfr_arguments"], vfr_arguments())
            self.assertEqual(media["input_timing_strategy"], "image2_microsecond_setpts_table")
            self.assertEqual(media["full_decode"], "passed")


if __name__ == "__main__":
    unittest.main()
