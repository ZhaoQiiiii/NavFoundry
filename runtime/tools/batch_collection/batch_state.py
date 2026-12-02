#!/usr/bin/env python3
"""批次状态：原子 JSON 文件 + 单调度器互斥锁。"""

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = "zero-foundry/batch-state-v1"


class StateError(Exception):
    pass


@contextmanager
def locked_file(path, message):
    """独占 flock；被占用时抛 StateError。用于单调度器/单批次互斥。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise StateError(message)
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def initial_state(batch_id):
    return {
        "schema": SCHEMA,
        "batch_id": batch_id,
        "closed": False,
        "scenes": {},
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


class StateStore:
    def __init__(self, batch_dir, batch_id):
        self.batch_dir = Path(batch_dir)
        self.batch_id = batch_id
        self.state_dir = self.batch_dir / "state"
        self.state_path = self.state_dir / "state.json"
        self.lock_path = self.state_dir / "scheduler.lock"
        self._lock_handle = None

    @contextmanager
    def locked(self):
        with locked_file(self.lock_path, "another batch scheduler is already running"):
            yield

    def load(self):
        if not self.state_path.is_file():
            return initial_state(self.batch_id)
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise StateError(f"cannot parse state: {exc}")
        if state.get("schema") != SCHEMA:
            raise StateError(f"unexpected state schema: {state.get('schema')!r}")
        if state.get("batch_id") != self.batch_id:
            raise StateError("state belongs to a different batch")
        return state

    def save(self, state):
        if state.get("schema") != SCHEMA:
            raise StateError("refusing to write a state with the wrong schema")
        state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)
