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
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CAPTION_VLM_CONFIG = str(REPO_ROOT / ".envs" / "caption_vlm.json")

PLAN_SCHEMA = "nav-foundry/batch-plan-v1"
MANIFEST_SCHEMA = "nav-foundry/batch-manifest-v2"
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


def _validate_scene_uniqueness(scenes, dataset_name, batch_id):
    seen_keys = {}
    seen_containers = {}
    for scene in scenes:
        key = scene["scene_key"]
        scene_name = scene["scene_name"]
        if key in seen_keys:
            raise RuntimeError(
                "duplicate scene_key for scenes %r and %r: %s"
                % (seen_keys[key], scene_name, key))
        seen_keys[key] = scene_name
        container = re.sub(
            r"[^A-Za-z0-9_.-]", "-",
            f"zf-{batch_id}-dataset_{dataset_name}-scene_{scene_name}")
        if container in seen_containers:
            raise RuntimeError(
                "duplicate scene container name for scenes %r and %r: %s"
                % (seen_containers[container], scene_name, container))
        seen_containers[container] = scene_name


def create_or_load_batch_plan(batch_dir, batch_id, config):
    path = Path(batch_dir) / "batch_plan.json"
    if path.is_file():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("schema") != PLAN_SCHEMA or plan.get("batch_id") != batch_id:
            raise RuntimeError("existing batch_plan.json does not belong to this batch")
        _validate_scene_uniqueness(
            plan.get("scenes", []),
            plan.get("dataset_name", config["dataset_name"]),
            batch_id)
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
    _validate_scene_uniqueness(scenes, config["dataset_name"], batch_id)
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
        "committed_groups": {},
        "missing_groups": None,
        "last_error": "",
        "exit_code": None,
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


def _maybe_export_batch(batch_dir, log=print):
    try:
        if str(TOOLS_ROOT) not in sys.path:
            sys.path.insert(0, str(TOOLS_ROOT))
        from data_manager.export_batch import export_batch_dataset
        export_batch_dataset(Path(batch_dir))
    except Exception as exc:
        log(f"[scheduler] export failed: {exc}")


def caption_scene_artifacts(scene_dir, vlm_config_path, force=False, log=print):
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from shared.sequence_caption import (
            generate_dataset_captions,
            load_vlm_config,
        )
        config = load_vlm_config(vlm_config_path)
        rows = generate_dataset_captions(
            Path(scene_dir), vlm_config=config, force=bool(force))
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and row.get("status") == "failed":
                log(
                    f"[scheduler] caption failed for {scene_dir}: "
                    f"{row.get('sequence_id')}: {row.get('error')}")
    except Exception as exc:
        log(f"[scheduler] caption failed for {scene_dir}: {exc}")


def build_batch_manifest(batch_dir, batch_id, state, plan, closed_partial=False):
    batch_dir = Path(batch_dir)
    scenes = []
    complete = True
    for scene in plan.get("scenes", []):
        entry = state["scenes"].get(scene["scene_key"], {})
        groups = []
        for gid in _sort_group_ids(entry.get("committed_groups", {})):
            ref = entry["committed_groups"][gid]
            manifest_path = batch_dir / ref["manifest"]
            groups.append({
                "group_id": gid,
                "manifest": ref["manifest"],
                "sha256": sha256_file(manifest_path) if manifest_path.is_file() else "",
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
        "scenes": scenes,
    }
    atomic_write_json(batch_dir / "manifests" / "batch-v1.json", payload)
    return payload


class RealRunner:
    """调用 pipelines/scene2data/runtime/utils/run_scene.sh 的默认执行器。"""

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
        script = self.project_root / "pipelines" / "scene2data" / "runtime" / "utils" / "run_scene.sh"
        cmd = [
            "bash", str(script),
            "--batch-dir", str(spec["batch_dir"]),
            "--batch-id", str(spec["batch_id"]),
            "--scene-key", str(spec["scene_key"]),
            "--scene-dir", str(spec["scene_dir"]),
            "--work-dir", str(spec["work_dir"]),
            "--target-type", str(spec["target_type"]),
            "--yaw-mode", str(spec["yaw_mode"]),
            "--groups", str(spec["groups"]),
            "--targets", str(spec["targets"]),
            "--lidar-enabled", str(spec["lidar"]),
            "--gpu", str(spec["gpu"]),
            "--image", str(spec["image"]),
            "--timeout", str(spec["timeout"]),
        ]
        cmd += ["--plan-callback", self._plan_callback()]

        work_dir = Path(spec["work_dir"])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        (work_dir / "runner.log").write_text(
            f"$ {' '.join(cmd)}\n\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}\n",
            encoding="utf-8",
        )
        status_file = work_dir / "scene_status.json"
        if status_file.is_file():
            try:
                return json.loads(status_file.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return {"exit_code": proc.returncode}


class Scheduler:
    def __init__(self, batch_dir, batch_id, config, runner,
                 log=print, reconcile=None,
                 caption_vlm_config=DEFAULT_CAPTION_VLM_CONFIG,
                 caption_force=False):
        self.batch_dir = Path(batch_dir)
        self.batch_id = batch_id
        self.config = config
        self.runner = runner
        self.log = log
        self.reconcile = reconcile
        self.caption_vlm_config = caption_vlm_config
        self.caption_force = bool(caption_force)
        self.captioned_scenes = set()
        self.store = batch_state.StateStore(self.batch_dir, batch_id)
        self._lock = threading.Lock()
        self._caption_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._gpus = None
        self._gpu_counter = 0
        self.stop_event = threading.Event()
        self.state = None
        self.plan = None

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
                for key in keys:
                    self._caption_scene(
                        key, self.state["scenes"][key].get("status"))
                payload = build_batch_manifest(self.batch_dir, self.batch_id, self.state, self.plan)
                self.state["closed"] = True
                self.store.save(self.state)
                _maybe_export_batch(self.batch_dir, self.log)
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
                if self.state["scenes"][key].get("status") in TERMINAL:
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

    def _prepare_scene_run(self, key):
        work_dir = self.batch_dir / "scenes" / key
        for path in (
                work_dir,
                self.batch_dir / "plans" / key,
                self.batch_dir / "artifacts" / key,
                self.batch_dir / "groups" / key):
            shutil.rmtree(path, ignore_errors=True)
        self._update_scene(key, lambda entry: (
            entry.clear(),
            entry.update(initial_scene_entry()),
            entry.update(status="collecting"),
        ))
        return work_dir

    def _process_scene(self, key):
        scene = self._find_scene(key)
        entry = self.state["scenes"][key]
        if entry.get("status") in TERMINAL:
            return
        work_dir = self._prepare_scene_run(key)
        spec = {
            "batch_dir": str(self.batch_dir),
            "batch_id": self.batch_id,
            "scene_key": key,
            "scene_name": scene["scene_name"],
            "scene_dir": scene["scene_dir"],
            "work_dir": str(work_dir),
            "target_type": self.config["target_type"],
            "yaw_mode": self.config.get("yaw_mode", "LOOK_FORWARD"),
            "groups": self.config.get("groups", 1),
            "targets": self.config.get("targets", 0),
            "lidar": self.config.get("lidar", True),
            "gpu": self._next_gpu(),
            "image": self.config.get("image", "nav-foundry:scene2data"),
            "timeout": self.config.get("timeout", 3600),
        }
        self.log(f"[scheduler] {key} start")
        result = self.runner.run(spec) or {}
        status = self._read_json(work_dir / "scene_status.json") or {}
        exit_code = int(status.get("exit_code", result.get("exit_code", 1)))
        if self.stop_event.is_set():
            self._update_scene(key, lambda state_entry: state_entry.update(
                status="pending", exit_code=exit_code, last_error="interrupted"))
            return
        plan_file = self.batch_dir / "plans" / key / "plan.json"
        if not plan_file.is_file():
            self._update_scene(key, lambda state_entry: state_entry.update(
                status="plan_failed",
                missing_groups=[],
                exit_code=exit_code,
                last_error="frozen plan was not persisted",
            ))
            return
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        plan_groups = {
            str(group["group_id"]): group
            for group in plan.get("groups", [])
        }
        committed_now = self._commit_scene(
            scene, entry, plan, work_dir, plan_groups)
        missing_now = [
            gid for gid in plan_groups if gid not in entry["committed_groups"]
        ]
        if not missing_now:
            final_status = "complete"
        elif entry["committed_groups"]:
            final_status = "partial"
        else:
            final_status = "failed"
        self._update_scene(key, lambda state_entry: state_entry.update(
            status=final_status,
            missing_groups=missing_now,
            exit_code=exit_code,
        ))
        self.log(
            f"[scheduler] {key} done: status={final_status} "
            f"committed={committed_now} missing={missing_now}")
        self._caption_scene(key, final_status)

    def _caption_scene(self, scene_key, status):
        if status not in ("complete", "partial"):
            return
        with self._caption_lock:
            if scene_key in self.captioned_scenes:
                return
            self.captioned_scenes.add(scene_key)
        if not self.caption_vlm_config:
            self.log(
                "[scheduler] caption failed: caption config path missing; "
                "run scripts/setup_caption.sh")
            return
        caption_scene_artifacts(
            self.batch_dir / "artifacts" / scene_key,
            self.caption_vlm_config,
            force=self.caption_force,
            log=self.log,
        )

    def _commit_scene(self, scene, entry, plan, work_dir, plan_groups):
        committed = []
        results_dir = work_dir / "group_results"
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
            candidate = work_dir / "groups" / group_id
            expected = int(plan_groups[group_id]["expected_samples"])
            try:
                payload = manifest.commit_group(
                    batch_dir=self.batch_dir,
                    scene_key=scene["scene_key"],
                    group_id=group_id,
                    candidate_dir=candidate,
                    expected_samples=expected,
                    plan_sha256=plan.get("plan_sha256", ""),
                    batch_id=self.batch_id,
                )
            except (manifest.ManifestError, OSError) as exc:
                self.log(
                    f"[scheduler] commit {scene['scene_key']} "
                    f"group {group_id} failed: {exc}")
                continue
            entry["committed_groups"][group_id] = {
                "manifest": f"groups/{scene['scene_key']}/{group_id}.json",
                "committed_at": payload.get("committed_at", ""),
            }
            committed.append(group_id)
        return committed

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
        payload = build_batch_manifest(
            batch_dir, batch_id, state, plan, closed_partial=bool(partial and cancelled))
        _maybe_export_batch(batch_dir)
        return payload


def reconcile_containers(batch_id):
    try:
        result = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"label=nav-foundry.batch_id={batch_id}",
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
        "image": args.image,
        "timeout": args.timeout,
        "gpu": args.gpu,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="NavFoundry 批量采集调度器")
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
    run_parser.add_argument("--image", default="nav-foundry:scene2data")
    run_parser.add_argument("--timeout", type=int, default=3600)
    run_parser.add_argument("--gpu", default="")
    run_parser.add_argument("--caption-vlm-config",
                            default=DEFAULT_CAPTION_VLM_CONFIG)
    run_parser.add_argument("--caption-force", action="store_true")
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
        reconcile=reconcile_containers,
        caption_vlm_config=args.caption_vlm_config,
        caption_force=args.caption_force,
    )

    def stop(signum, frame):
        if scheduler.stop_event.is_set():
            os._exit(130)
        scheduler.stop_event.set()
        print("[scheduler] stop requested; stopping running scene containers", file=sys.stderr)
        threading.Thread(target=reconcile_containers, args=(scheduler.batch_id,), daemon=True).start()

    import signal
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    payload = scheduler.run()
    if payload is None:
        print("[scheduler] interrupted; state saved, rerun to resume", file=sys.stderr)
        return 130
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload.get("complete") else 1


if __name__ == "__main__":
    sys.exit(main())
