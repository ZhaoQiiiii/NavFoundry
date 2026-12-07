#!/usr/bin/env python3
"""宿主机批量采集调度器：批次计划、场景尝试、组提交、恢复与批次 Manifest。"""

import argparse
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import batch_state
import manifest
import scene_plan

TOOLS_ROOT = Path(__file__).resolve().parents[1]
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

PLAN_SCHEMA = "zero-foundry/batch-plan-v1"
MANIFEST_SCHEMA = "zero-foundry/batch-manifest-v1"
TERMINAL = {"complete", "partial", "failed", "plan_failed", "cancelled"}
CONFIG_KEYS = ("target_type", "groups", "targets", "yaw_mode", "lidar")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path):
    return manifest.sha256_file(path)


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sanitize(text):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")
    return cleaned or "scene"


def config_hash(config):
    payload = {key: config.get(key) for key in CONFIG_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def scene_key(dataset_name, scene_name, target_type, cfg_hash):
    return sanitize(f"{dataset_name}.{scene_name}.{target_type}.{cfg_hash}")


def discover_scenes(dataset_dir, target_scene="", max_scenes=0):
    names = sorted(path.name for path in Path(dataset_dir).iterdir() if path.is_dir())
    if target_scene:
        names = [name for name in names if name == target_scene]
    if max_scenes and int(max_scenes) > 0:
        names = names[: int(max_scenes)]
    return names


def create_or_load_batch_plan(batch_dir, batch_id, config):
    path = Path(batch_dir) / "batch_plan.json"
    if path.is_file():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("schema") != PLAN_SCHEMA or plan.get("batch_id") != batch_id:
            raise RuntimeError("existing batch_plan.json does not belong to this batch")
        return plan

    cfg_hash = config_hash(config)
    scenes = [
        {
            "scene_key": scene_key(config["dataset_name"], name, config["target_type"], cfg_hash),
            "scene_name": name,
            "scene_dir": str(Path(config["dataset_dir"]) / name),
            "expected_groups": int(config["groups"]),
        }
        for name in discover_scenes(
            config["dataset_dir"], config.get("target_scene", ""), config.get("max_scenes", 0)
        )
    ]
    plan = {
        "schema": PLAN_SCHEMA,
        "batch_id": batch_id,
        "created_at": now(),
        "dataset_name": config["dataset_name"],
        "target_type": config["target_type"],
        "config_hash": cfg_hash,
        "config": {key: config.get(key) for key in CONFIG_KEYS},
        "scenes": scenes,
    }
    atomic_write_json(path, plan)
    return plan


def initial_scene_entry():
    return {
        "status": "pending",
        "attempts": [],
        "committed_groups": {},
        "missing_groups": None,
        "plan_ready": False,
        "last_error": "",
    }


def detect_gpus():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def freeze_plan(candidate, frozen, plans_dir, scene_key_name):
    candidate = Path(candidate)
    errors = scene_plan.validate(candidate / "plan.json", candidate)
    if errors:
        raise RuntimeError("; ".join(errors))
    for dest in (Path(frozen), Path(plans_dir) / scene_key_name):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(candidate, tmp)
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)


def _sort_group_ids(group_ids):
    return sorted(group_ids, key=lambda gid: (0, int(gid)) if str(gid).isdigit() else (1, str(gid)))


def build_batch_manifest(batch_dir, batch_id, state, plan, closed_partial=False):
    batch_dir = Path(batch_dir)
    scenes = []
    complete = True
    export_failures = []
    for scene in plan.get("scenes", []):
        entry = state["scenes"].get(scene["scene_key"], {})
        groups = []
        for gid in _sort_group_ids(entry.get("committed_groups", {})):
            ref = entry["committed_groups"][gid]
            manifest_path = batch_dir / ref["manifest"]
            groups.append({
                "group_id": gid,
                "attempt_id": ref["attempt_id"],
                "manifest": ref["manifest"],
                "sha256": sha256_file(manifest_path) if manifest_path.is_file() else "",
            })
            export_status = (ref.get("wam_export") or {}).get(
                "status", "missing")
            if export_status not in ("ok", "disabled"):
                export_failures.append({
                    "scene_key": scene["scene_key"],
                    "group_id": gid,
                    "status": export_status,
                })
        missing = _sort_group_ids(entry.get("missing_groups") or [])
        status = entry.get("status", "pending")
        if status != "complete" or missing:
            complete = False

        plan_file = batch_dir / "plans" / scene["scene_key"] / "plan.json"
        frozen_plan = None
        if plan_file.is_file():
            try:
                frozen_plan = json.loads(plan_file.read_text(encoding="utf-8"))
            except ValueError:
                frozen_plan = None
        quota_shortfall = int(frozen_plan.get("quota_shortfall", 0)) if frozen_plan else None
        if frozen_plan is None or quota_shortfall:
            complete = False

        scenes.append({
            "scene_key": scene["scene_key"],
            "scene_name": scene.get("scene_name", ""),
            "status": status,
            "expected_groups": int(scene.get("expected_groups", 0)),
            "groups_requested": int(frozen_plan.get("groups_requested", 0)) if frozen_plan else 0,
            "quota_shortfall": quota_shortfall,
            "plan": f"plans/{scene['scene_key']}/plan.json" if frozen_plan else "",
            "plan_sha256": frozen_plan.get("plan_sha256", "") if frozen_plan else "",
            "groups": groups,
            "missing_groups": missing,
        })
    plan_path = batch_dir / "batch_plan.json"
    payload = {
        "schema": MANIFEST_SCHEMA,
        "batch_id": batch_id,
        "batch_plan": "batch_plan.json",
        "batch_plan_sha256": sha256_file(plan_path) if plan_path.is_file() else "",
        "created_at": now(),
        "complete": bool(complete and not closed_partial),
        "closed_partial": bool(closed_partial),
        "config": plan.get("config", {}),
        "wam_export": {
            "complete": not export_failures,
            "failures": export_failures,
        },
        "scenes": scenes,
    }
    atomic_write_json(batch_dir / "manifests" / "batch-v1.json", payload)
    return payload


class RealRunner:
    """调用 pipelines/scene2data/runtime/utils/run_attempt.sh 的默认执行器。"""

    def __init__(self, project_root, log=print):
        self.project_root = Path(project_root)
        self.log = log

    def _plan_callback(self):
        scheduler_py = Path(__file__).resolve()
        return (
            f"{sys.executable} {scheduler_py} freeze-plan "
            f'--candidate "$PLAN_CANDIDATE" --frozen "$PLAN_FROZEN" '
            f'--plans-dir "$PLANS_DIR" --scene-key "$SCENE_KEY"'
        )

    def run(self, spec):
        script = self.project_root / "pipelines" / "scene2data" / "runtime" / "utils" / "run_attempt.sh"
        cmd = [
            "bash", str(script),
            "--batch-dir", str(spec["batch_dir"]),
            "--batch-id", str(spec["batch_id"]),
            "--attempt-id", str(spec["attempt_id"]),
            "--scene-key", str(spec["scene_key"]),
            "--scene-dir", str(spec["scene_dir"]),
            "--attempt-dir", str(spec["attempt_dir"]),
            "--target-type", str(spec["target_type"]),
            "--yaw-mode", str(spec["yaw_mode"]),
            "--groups", str(spec["groups"]),
            "--targets", str(spec["targets"]),
            "--lidar-enabled", str(spec["lidar"]),
            "--gpu", str(spec["gpu"]),
            "--image", str(spec["image"]),
            "--timeout", str(spec["timeout"]),
        ]
        if spec.get("collect_only"):
            cmd += [
                "--collect-only",
                "--plan-dir", str(Path(spec["batch_dir"]) / "plans" / spec["scene_key"]),
                "--group-ids", ",".join(spec.get("group_ids") or []),
            ]
        else:
            cmd += ["--plan-callback", self._plan_callback()]

        attempt_dir = Path(spec["attempt_dir"])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        (attempt_dir / "runner.log").write_text(
            f"$ {' '.join(cmd)}\n\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}\n",
            encoding="utf-8",
        )
        status_file = attempt_dir / "attempt_status.json"
        if status_file.is_file():
            try:
                return json.loads(status_file.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return {"exit_code": proc.returncode}


class Scheduler:
    def __init__(self, batch_dir, batch_id, config, runner, max_attempts=None,
                 log=print, reconcile=None):
        self.batch_dir = Path(batch_dir)
        self.batch_id = batch_id
        self.config = config
        self.runner = runner
        self.max_attempts = int(max_attempts if max_attempts is not None else config.get("max_attempts", 2))
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.log = log
        self.reconcile = reconcile
        self.store = batch_state.StateStore(self.batch_dir, batch_id)
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._gpus = None
        self._gpu_counter = 0
        self.stop_event = threading.Event()
        self.state = None
        self.plan = None
        self.export_failures = 0

    def _concurrency(self, scene_count):
        value = self.config.get("concurrency", "auto")
        if value in (None, "", "auto"):
            return 1
        count = max(1, int(value))
        return min(count, scene_count) if scene_count else count

    def _next_gpu(self):
        fixed = self.config.get("gpu")
        if fixed:
            return fixed
        with self._gpu_lock:
            if self._gpus is None:
                self._gpus = detect_gpus()
            if not self._gpus:
                raise RuntimeError("no GPU detected; pass --gpu <uuid>")
            gpu = self._gpus[self._gpu_counter % len(self._gpus)]
            self._gpu_counter += 1
            return gpu

    def _update_scene(self, key, mutate):
        with self._lock:
            entry = self.state["scenes"][key]
            mutate(entry)
            entry["updated_at"] = now()
            self.store.save(self.state)

    def run(self):
        self.batch_dir.mkdir(parents=True, exist_ok=True)
        host_lock = self.batch_dir.parent / ".scheduler.lock"
        with batch_state.locked_file(
            host_lock, "another batch scheduler is already running on this host"
        ):
            return self._run_locked()

    def _run_locked(self):
        with self.store.locked():
            self.state = self.store.load()
            if self.state.get("closed"):
                raise RuntimeError("batch is already closed; start a new batch id")
            if self.reconcile:
                self.reconcile(self.batch_id)
            self.plan = create_or_load_batch_plan(self.batch_dir, self.batch_id, self.config)
            for scene in self.plan["scenes"]:
                self.state["scenes"].setdefault(scene["scene_key"], initial_scene_entry())
            self.store.save(self.state)

            keys = [scene["scene_key"] for scene in self.plan["scenes"]]
            if not keys:
                raise RuntimeError(
                    f"no scenes matched under {self.config['dataset_dir']}; "
                    "check --target-scene / --max-scenes"
                )
            concurrency = self._concurrency(len(keys))
            work = queue.Queue()
            for key in keys:
                work.put(key)
            threads = [
                threading.Thread(target=self._worker, args=(work,), daemon=True)
                for _ in range(concurrency)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            if all(self.state["scenes"][key]["status"] in TERMINAL for key in keys):
                payload = build_batch_manifest(self.batch_dir, self.batch_id, self.state, self.plan)
                self.state["closed"] = True
                self.store.save(self.state)
                return payload
            self.store.save(self.state)
            return None

    def _worker(self, work):
        while not self.stop_event.is_set():
            try:
                key = work.get_nowait()
            except queue.Empty:
                return
            try:
                if self.state["scenes"][key].get("status") in ("complete", "cancelled"):
                    continue
                self._process_scene(key)
            except Exception as exc:  # 单个场景失败不拖垮整批
                self.log(f"[scheduler] scene {key} failed: {exc}")
                self._update_scene(key, lambda entry: entry.update(status="failed", last_error=str(exc)))

    def _find_scene(self, key):
        for scene in self.plan["scenes"]:
            if scene["scene_key"] == key:
                return scene
        raise KeyError(key)

    def _recover_committed_groups(self, key, plan_ids):
        """重扫已提交的组 Manifest；恢复“Manifest 已写、状态未落盘”的场景。"""
        entry = self.state["scenes"][key]
        recovered = []
        for group_id in plan_ids:
            if group_id in entry["committed_groups"]:
                continue
            manifest_dir = self.batch_dir / "groups" / key / group_id
            if not manifest_dir.is_dir():
                continue
            for manifest_path in sorted(manifest_dir.glob("*.json"), reverse=True):
                if not manifest.verify_manifest(manifest_path):
                    continue
                try:
                    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                entry["committed_groups"][group_id] = {
                    "attempt_id": payload.get("attempt_id", manifest_path.stem),
                    "manifest": manifest_path.relative_to(self.batch_dir).as_posix(),
                    "committed_at": payload.get("committed_at", ""),
                }
                entry["committed_groups"][group_id]["wam_export"] = \
                    self._export_committed_group(
                        self._find_scene(key), group_id,
                        entry["committed_groups"][group_id]["attempt_id"])
                recovered.append(group_id)
                break
        return recovered

    def _process_scene(self, key):
        scene = self._find_scene(key)
        entry = self.state["scenes"][key]

        # 恢复时始终以已冻结计划为准：重扫已提交组、推导缺失组，绝不重新生成计划
        existing_plan = self.batch_dir / "plans" / key / "plan.json"
        frozen_plan = None
        plan_ids = []
        if existing_plan.is_file():
            frozen_plan = json.loads(existing_plan.read_text(encoding="utf-8"))
            plan_ids = [str(group["group_id"]) for group in frozen_plan.get("groups", [])]
            recovered = self._recover_committed_groups(key, plan_ids)
            missing = [gid for gid in plan_ids if gid not in entry["committed_groups"]]
            if entry.get("missing_groups") != missing or not entry.get("plan_ready") or recovered:
                self._update_scene(key, lambda state_entry: state_entry.update(
                    plan_ready=True, missing_groups=missing))
            if not missing:
                self._update_scene(key, lambda state_entry: state_entry.update(status="complete"))
                return

        attempt_no = len(entry["attempts"])
        if attempt_no >= self.max_attempts:
            # 尝试次数已耗尽（含上次被硬杀的情况）：直接落终态，避免永久卡住
            if frozen_plan is None:
                self._update_scene(key, lambda state_entry: state_entry.update(
                    status="plan_failed", missing_groups=state_entry.get("missing_groups") or [],
                    last_error="no frozen plan and attempt budget exhausted"))
            else:
                missing = [gid for gid in plan_ids if gid not in entry["committed_groups"]]
                status = "partial" if entry["committed_groups"] else "failed"
                self._update_scene(key, lambda state_entry: state_entry.update(
                    status=status, missing_groups=missing,
                    last_error="attempt budget exhausted"))
            return
        while attempt_no < self.max_attempts and not self.stop_event.is_set():
            attempt_no += 1
            attempt_id = f"a{attempt_no}"
            missing = entry.get("missing_groups")
            collect_only = bool(entry.get("plan_ready")) and missing is not None
            group_ids = _sort_group_ids(missing) if collect_only else []
            attempt_dir = self.batch_dir / "attempts" / key / attempt_id
            spec = {
                "batch_dir": str(self.batch_dir),
                "batch_id": self.batch_id,
                "attempt_id": attempt_id,
                "scene_key": key,
                "scene_name": scene["scene_name"],
                "scene_dir": scene["scene_dir"],
                "attempt_dir": str(attempt_dir),
                "target_type": self.config["target_type"],
                "yaw_mode": self.config.get("yaw_mode", "LOOK_FORWARD"),
                "groups": self.config.get("groups", 1),
                "targets": self.config.get("targets", 0),
                "lidar": self.config.get("lidar", True),
                "gpu": self._next_gpu(),
                "image": self.config.get("image", "zero-foundry:scene2data"),
                "timeout": self.config.get("timeout", 3600),
                "collect_only": collect_only,
                "group_ids": group_ids,
            }
            attempt_record = {
                "attempt_id": attempt_id,
                "attempt_dir": str(attempt_dir),
                "collect_only": collect_only,
                "group_ids": group_ids,
                "status": "running",
                "started_at": now(),
            }
            self._update_scene(key, lambda state_entry: (
                state_entry["attempts"].append(attempt_record),
                state_entry.update(status="collecting" if collect_only else "planning"),
            ))

            self.log(f"[scheduler] {key} {attempt_id} start (collect_only={collect_only})")
            result = self.runner.run(spec) or {}
            status = self._read_json(attempt_dir / "attempt_status.json") or {}
            exit_code = int(status.get("exit_code", result.get("exit_code", 1)))
            attempt_record.update(exit_code=exit_code, finished_at=now())

            plan_file = self.batch_dir / "plans" / key / "plan.json"
            if not plan_file.is_file():
                final = attempt_no >= self.max_attempts
                self._update_scene(key, lambda state_entry: state_entry.update(
                    status="plan_failed" if final else "planning",
                    last_error="frozen plan was not persisted",
                ))
                if final:
                    return
                continue

            plan = json.loads(plan_file.read_text(encoding="utf-8"))
            plan_groups = {str(group["group_id"]): group for group in plan.get("groups", [])}
            self._update_scene(key, lambda state_entry: state_entry.update(plan_ready=True))
            committed_now = self._commit_attempt(scene, entry, plan, attempt_dir, attempt_id, plan_groups)
            missing_now = [gid for gid in plan_groups if gid not in entry["committed_groups"]]

            with self._lock:
                attempt_record["status"] = "complete" if not missing_now else "failed"
                attempt_record["committed_groups"] = committed_now
                entry["missing_groups"] = missing_now
                if not missing_now:
                    entry["status"] = "complete"
                elif attempt_no >= self.max_attempts or self.stop_event.is_set():
                    entry["status"] = "partial" if entry["committed_groups"] else "failed"
                else:
                    entry["status"] = "collecting"
                entry["updated_at"] = now()
                self.store.save(self.state)
            self.log(
                f"[scheduler] {key} {attempt_id} done: committed={committed_now} missing={missing_now}"
            )
            if not missing_now or attempt_no >= self.max_attempts:
                return

    def _commit_attempt(self, scene, entry, plan, attempt_dir, attempt_id, plan_groups):
        committed = []
        results_dir = attempt_dir / "group_results"
        if not results_dir.is_dir():
            return committed
        for result_file in sorted(results_dir.glob("group_*.json")):
            try:
                result = json.loads(result_file.read_text(encoding="utf-8"))
            except ValueError:
                continue
            group_id = str(result.get("group_id", ""))
            if group_id not in plan_groups or result.get("status") != "complete":
                continue
            candidate = attempt_dir / "groups" / group_id
            expected = int(plan_groups[group_id]["expected_samples"])
            try:
                payload = manifest.commit_group(
                    batch_dir=self.batch_dir,
                    scene_key=scene["scene_key"],
                    group_id=group_id,
                    attempt_id=attempt_id,
                    candidate_dir=candidate,
                    expected_samples=expected,
                    plan_sha256=plan.get("plan_sha256", ""),
                    batch_id=self.batch_id,
                )
            except (manifest.ManifestError, OSError) as exc:
                self.log(f"[scheduler] commit {scene['scene_key']} group {group_id} failed: {exc}")
                continue
            entry["committed_groups"][group_id] = {
                "attempt_id": attempt_id,
                "manifest": f"groups/{scene['scene_key']}/{group_id}/{attempt_id}.json",
                "committed_at": payload.get("committed_at", ""),
            }
            export_result = self._export_committed_group(scene, group_id, attempt_id)
            entry["committed_groups"][group_id]["wam_export"] = export_result
            committed.append(group_id)
        return committed

    def _export_committed_group(self, scene, group_id, attempt_id):
        """Export only an accepted, frozen group artifact."""
        wam = self.config.get("wam_export") or {}
        if not wam.get("enabled", True):
            return {"status": "disabled"}
        phases = wam.get("phases", [1, 2])
        if isinstance(phases, str):
            phases = [int(part) for part in phases.split(",") if part.strip()]
        v_cmd = wam.get("v_cmd_mps")
        if v_cmd in ("", "null"):
            v_cmd = None
        elif v_cmd is not None:
            v_cmd = float(v_cmd)

        pitch = wam.get("camera_pitch_deg")
        if pitch in ("", "null"):
            pitch = None
        elif pitch is not None:
            pitch = float(pitch)

        source = (self.batch_dir / "artifacts" / scene["scene_key"]
                  / group_id / attempt_id)
        output = Path(wam.get("output_dir") or (self.batch_dir / "wam"))
        output.mkdir(parents=True, exist_ok=True)
        try:
            from wam_dataset.build import build_dataset
            result = build_dataset(source, output, {
                "phases": phases, "v_cmd_mps": v_cmd,
                "camera_pitch_deg": pitch,
            })
        except Exception as exc:  # export must not undo a committed group
            self.log(
                f"[scheduler] wam export {scene['scene_key']} {group_id} failed: {exc}")
            return {"status": "failed", "reason": str(exc)}

        if not result.get("published"):
            status = "failed"
        elif result.get("phase2_unavailable"):
            status = "phase2_unavailable"
        else:
            status = "ok"
        if status != "ok":
            self.export_failures += 1
            self.log(
                f"[scheduler] wam export {scene['scene_key']} {group_id}: {status}")
        return {
            "status": status,
            "export_id": result.get("export_id"),
            "phase1_samples": result.get("phase1_samples", 0),
            "phase2_samples": result.get("phase2_samples", 0),
        }

    @staticmethod
    def _read_json(path):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


def close_batch(batch_dir, batch_id, partial=False):
    batch_dir = Path(batch_dir)
    store = batch_state.StateStore(batch_dir, batch_id)
    with store.locked():
        state = store.load()
        existing_manifest = batch_dir / "manifests" / "batch-v1.json"
        if state.get("closed") and existing_manifest.is_file():
            # 已冻结批次不可变；避免 close --partial 把完整批次降级
            return json.loads(existing_manifest.read_text(encoding="utf-8"))
        plan_path = batch_dir / "batch_plan.json"
        if not plan_path.is_file():
            raise RuntimeError("batch_plan.json not found")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        cancelled = []
        for scene in plan.get("scenes", []):
            entry = state["scenes"].setdefault(scene["scene_key"], initial_scene_entry())
            if entry["status"] not in TERMINAL:
                if not partial:
                    raise RuntimeError(
                        f"scene {scene['scene_key']} is not terminal ({entry['status']}); pass --partial"
                    )
                entry["status"] = "cancelled"
                entry["missing_groups"] = entry.get("missing_groups") or []
                cancelled.append(scene["scene_key"])
        state["closed"] = True
        store.save(state)
        return build_batch_manifest(
            batch_dir, batch_id, state, plan, closed_partial=bool(partial and cancelled))


def reconcile_containers(batch_id):
    try:
        result = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"label=zero-foundry.batch_id={batch_id}",
             "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    for name in result.stdout.splitlines():
        name = name.strip()
        if name:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)


def _config_from_args(args):
    v_cmd_raw = str(args.wam_v_cmd)
    pitch_raw = str(args.wam_camera_pitch)
    return {
        "dataset_name": args.dataset_name,
        "dataset_dir": args.dataset_dir,
        "target_type": args.target_type,
        "groups": args.groups,
        "targets": args.targets,
        "yaw_mode": args.yaw_mode,
        "lidar": args.lidar,
        "max_scenes": args.max_scenes,
        "target_scene": args.target_scene,
        "concurrency": args.concurrency,
        "max_attempts": args.max_attempts,
        "image": args.image,
        "timeout": args.timeout,
        "gpu": args.gpu,
        "wam_export": {
            "enabled": str(args.wam_enabled).lower() not in ("false", "0", "no"),
            "phases": [
                int(part) for part in str(args.wam_phases).split(",")
                if part.strip()
            ],
            "v_cmd_mps": (
                None if v_cmd_raw in ("", "null") else float(v_cmd_raw)),
            "camera_pitch_deg": (
                None if pitch_raw in ("", "null") else float(pitch_raw)),
            "output_dir": args.wam_output,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="ZeroFoundry 批量采集调度器")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run")
    run_parser.add_argument("--batch-dir", required=True)
    run_parser.add_argument("--batch-id", required=True)
    run_parser.add_argument("--dataset-dir", required=True)
    run_parser.add_argument("--dataset-name", required=True)
    run_parser.add_argument("--target-type", required=True)
    run_parser.add_argument("--groups", type=int, required=True)
    run_parser.add_argument("--targets", type=int, default=0)
    run_parser.add_argument("--yaw-mode", default="")
    run_parser.add_argument("--lidar", default="True")
    run_parser.add_argument("--max-scenes", type=int, default=0)
    run_parser.add_argument("--target-scene", default="")
    run_parser.add_argument("--concurrency", default="auto")
    run_parser.add_argument("--max-attempts", type=int, default=2)
    run_parser.add_argument("--image", default="zero-foundry:scene2data")
    run_parser.add_argument("--timeout", type=int, default=3600)
    run_parser.add_argument("--gpu", default="")
    run_parser.add_argument("--wam-enabled", default="True")
    run_parser.add_argument("--wam-phases", default="1,2")
    run_parser.add_argument("--wam-v-cmd", default="")
    run_parser.add_argument("--wam-camera-pitch", default="")
    run_parser.add_argument("--wam-output", default="")
    run_parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[4]))

    freeze_parser = sub.add_parser("freeze-plan")
    freeze_parser.add_argument("--candidate", required=True)
    freeze_parser.add_argument("--frozen", required=True)
    freeze_parser.add_argument("--plans-dir", required=True)
    freeze_parser.add_argument("--scene-key", required=True)

    close_parser = sub.add_parser("close")
    close_parser.add_argument("--batch-dir", required=True)
    close_parser.add_argument("--batch-id", required=True)
    close_parser.add_argument("--partial", action="store_true")

    status_parser = sub.add_parser("status")
    status_parser.add_argument("--batch-dir", required=True)
    status_parser.add_argument("--batch-id", required=True)

    args = parser.parse_args(argv)

    if args.command == "freeze-plan":
        try:
            freeze_plan(args.candidate, args.frozen, args.plans_dir, args.scene_key)
        except RuntimeError as exc:
            print(f"冻结计划失败: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "close":
        payload = close_batch(args.batch_dir, args.batch_id, partial=args.partial)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "status":
        store = batch_state.StateStore(args.batch_dir, args.batch_id)
        print(json.dumps(store.load(), indent=2, sort_keys=True))
        return 0

    config = _config_from_args(args)
    runner = RealRunner(args.project_root)
    scheduler = Scheduler(
        args.batch_dir, args.batch_id, config, runner,
        max_attempts=args.max_attempts, reconcile=reconcile_containers,
    )

    def stop(signum, frame):
        if scheduler.stop_event.is_set():
            os._exit(130)
        scheduler.stop_event.set()
        print("[scheduler] stop requested; stopping running attempt containers", file=sys.stderr)
        threading.Thread(target=reconcile_containers, args=(scheduler.batch_id,), daemon=True).start()

    import signal
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    payload = scheduler.run()
    if payload is None:
        print("[scheduler] interrupted; state saved, rerun to resume", file=sys.stderr)
        return 130
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload.get("wam_export", {}).get("complete", True):
        return 2
    return 0 if payload.get("complete") else 1


if __name__ == "__main__":
    sys.exit(main())
