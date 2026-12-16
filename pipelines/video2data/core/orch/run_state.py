"""Read-only access to a run's rows and state without starting any computation."""
import json
from pathlib import Path

from video2data.core.shared.storage.local import read_json


def load_run_rows(run: Path) -> list[dict]:
    """Return the run's rows from results.json or the latest stage manifest."""
    run = Path(run)
    results_path = run / "results.json"
    if results_path.is_file():
        return read_json(results_path)
    stages = run / "stages"
    if not stages.is_dir():
        return []
    candidates = sorted((path for path in stages.glob("*.json")
                         if not path.name.endswith(".state.json")),
                        key=lambda path: path.stat().st_mtime)
    for path in reversed(candidates):
        try:
            value = read_json(path).get("value")
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return value
    return []


def load_run_state(run: Path) -> dict:
    """Return state.json when readable, otherwise an empty mapping."""
    path = Path(run) / "state.json"
    if not path.is_file():
        return {}
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
