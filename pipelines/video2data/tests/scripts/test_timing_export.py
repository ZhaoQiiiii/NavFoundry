"""Timing export reads current Run artifacts; no legacy publication required."""

import csv
import json
from pathlib import Path

import pytest

from video2data.shared.storage.local import atomic_json, read_json
from video2data.shared.utils.timing import Recorder, span
from video2data.scripts.reports.export_timing import export

RUN_ID = "11111111-1111-1111-1111-111111111111"


def write_run(root, state=None, spans=True, results=True):
    run = Path(root) / "runs" / RUN_ID
    run.mkdir(parents=True)
    atomic_json(run / "config.json", {"namespace": "test_ns", "inputs": []})
    atomic_json(run / "identity.json", {"code_sha256": "e" * 64})
    atomic_json(run / "state.json", state or {
        "execution": "succeeded",
        "processing_complete": True,
        "sequence_available": True,
    })
    if results:
        atomic_json(run / "results.json", [{"sample_id": "video_1"}])
    else:
        stages = run / "stages"
        stages.mkdir()
        atomic_json(stages / "analysis.json",
                    {"value": [{"sample_id": "video_1"}], "files": []})
        atomic_json(stages / "analysis.state.json", {"execution": "succeeded"})
    atomic_json(run / "stage_history.json", [
        {"stage": "register", "execution": "succeeded",
         "run_id": "22222222-2222-2222-2222-222222222222"},
        {"stage": "quality", "execution": "succeeded",
         "run_id": "33333333-3333-3333-3333-333333333333"},
    ])
    if spans:
        with Recorder(run / "timing/spans.jsonl", RUN_ID).activate():
            with span("pipeline.execute", kind="run"):
                with span("quality.full_scan", kind="stage",
                          name_key="quality"):
                    with span("sample.execute", kind="sample",
                              sample_id="video_1"):
                        with span("quality.metrics"):
                            pass
    return run


def test_timing_export_without_legacy_publication(tmp_path):
    run = write_run(tmp_path, spans=True)
    assert not (run / "publication.json").exists()
    output = tmp_path / "timing-out"
    result = export(tmp_path, RUN_ID, output)
    assert result["available"] is True
    assert (output / "benchmark.json").is_file()
    assert (output / "substeps.csv").is_file()
    assert not (output / "model_requests.csv").exists()
    benchmark = json.loads((output / "benchmark.json").read_text())
    assert benchmark["run_id"] == RUN_ID
    assert benchmark["namespace"] == "test_ns"
    assert benchmark["sample_count"] == 1
    assert benchmark["available"] is True
    assert benchmark["detailed_timing"]["available"] is True
    with (output / "substeps.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["stage"] == "quality" and row["sample_id"] == "video_1"
               and row["operation"] == "quality.metrics" for row in rows)


def test_timing_export_without_spans_reports_unavailable(tmp_path):
    write_run(tmp_path, spans=False)
    output = tmp_path / "timing-out"
    result = export(tmp_path, RUN_ID, output)
    assert result["available"] is False
    assert result["reason"]
    benchmark = json.loads((output / "benchmark.json").read_text())
    assert benchmark["available"] is False
    assert benchmark["reason"]
    assert benchmark["total_wall_seconds"] is None
    with (output / "substeps.csv").open(encoding="utf-8-sig") as stream:
        assert list(csv.DictReader(stream)) == []


def test_timing_export_refuses_existing_output(tmp_path):
    write_run(tmp_path, spans=True)
    output = tmp_path / "timing-out"
    output.mkdir()
    kept = output / "keep.txt"
    kept.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="output_already_exists"):
        export(tmp_path, RUN_ID, output)
    assert kept.read_text(encoding="utf-8") == "keep"
    assert not (output / "benchmark.json").exists()


def test_timing_export_incomplete_run_uses_stage_fallback(tmp_path):
    write_run(tmp_path, results=False, spans=True, state={
        "execution": "interrupted",
        "failed_stage": "vipe",
        "error_code": "vipe_process_failed",
    })
    output = tmp_path / "timing-out"
    result = export(tmp_path, RUN_ID, output)
    assert result["samples"] == 1
    benchmark = json.loads((output / "benchmark.json").read_text())
    assert benchmark["execution"] == "interrupted"
    assert benchmark["failed_stage"] == "vipe"
    assert benchmark["error_code"] == "vipe_process_failed"
    assert benchmark["sample_count"] == 1
    stages = {row["stage"]: row for row in benchmark["stages"]}
    assert stages["quality"]["execution"] == "succeeded"
    assert stages["quality"]["wall_seconds"] > 0
