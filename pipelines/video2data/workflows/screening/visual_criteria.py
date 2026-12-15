"""对选定的历史人标问题重新做画面指标实验。

prepare 只登记、解码和冻结输入；run 才调用模型。一次失败不会把整批写成正常，
resume 只补失败/缺失项。这个入口沿用原视频，不重新生成、不改历史结果。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from video2data.common.inference import SharedModelClient, validate_shared_model
from video2data.common.storage.local import atomic_json, digest, locked, read_json, sha256
from video2data.configs.sections import load_task_settings
from video2data.tasks.annotation.vlm_caption import visual_criteria as op
from video2data.tasks.evaluation.dataset_statistics import visual_criteria as evaluation
from video2data.web.backend.resources import page_path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT.parent/"pipelines/video2data/configs/base.yaml"


def now():
    return datetime.now(timezone.utc).isoformat()


def modules(settings):
    if settings.get('operator') == 'feedback_criteria':
        from video2data.tasks.annotation.vlm_caption import feedback_criteria
        from video2data.tasks.evaluation.dataset_statistics import feedback_criteria as stats
        return feedback_criteria, stats
    if settings.get('operator') not in {None, 'visual_criteria'}:
        raise ValueError('unknown_visual_operator')
    return op, evaluation


def code_hash(settings=None):
    operator, stats = modules(settings or {})
    return digest([sha256(Path(__file__)), sha256(Path(operator.__file__)), sha256(Path(stats.__file__)), sha256(Path(op.__file__)),
                   sha256(ROOT/"video2data/common/inference/gateway.py"), sha256(ROOT/"video2data/common/storage/local.py")])


def command(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def evidence_indices(pts, settings):
    if len(pts) < 2 or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("invalid_source_pts")
    overview = {0, len(pts)-1}
    target = pts[0]
    while target < pts[-1]:
        overview.add(min(range(len(pts)), key=lambda i: abs(pts[i]-target)))
        target += 1/settings["overview_fps"]
    overview = sorted(overview)
    limit = settings["overview_max_frames"]
    if len(overview) > limit:
        overview = [overview[round(i*(len(overview)-1)/(limit-1))] for i in range(limit)]
    length = min(settings["burst_frames"], len(pts))
    dense = {}
    for burst, start in enumerate((0, max(0, len(pts)//2-length//2), len(pts)-length)):
        for frame in range(start, start+length):
            dense.setdefault(frame, burst)
    return overview, dense


def prepare(root, human_file, video_root, settings_path=DEFAULT,
            task="visual_criteria"):
    settings = load_task_settings(settings_path, task); validate_shared_model(settings["model"])
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    operator, stats = modules(settings)
    rows = stats.select_rows(read_json(human_file)["rows"])
    if not rows:
        raise ValueError("no_selected_samples")
    config = dict(version=operator.VERSION, namespace=root.name.replace("-", "_"), settings=settings, code_sha256=code_hash(settings),
                  human_input_sha256=sha256(human_file), excluded=sorted(stats.EXCLUDED), rows=rows)
    with locked(root/".lock"):
        if (root/"input.json").exists() and read_json(root/"input.json") != config:
            raise ValueError("frozen_input_changed_use_new_output")
        atomic_json(root/"input.json", config)
        started = time.monotonic(); prepared = []
        def prepare_one(row):
            sid = row["sample_id"]
            if not sid.replace("_", "").isalnum() or Path(row["source_filename"]).name != row["source_filename"]:
                raise ValueError("unsafe_sample_name")
            source = (Path(video_root)/row["source_filename"]).resolve()
            if sha256(source) != row["source_sha256"]:
                raise ValueError("source_hash_mismatch")
            folder = root/"samples"/sid; folder.mkdir(parents=True, exist_ok=True)
            cached = folder/"prepared.json"
            if cached.exists():
                data = read_json(cached)
                for e in data["overview"]+data["dense"]:
                    if sha256(e["path"]) != e["sha256"]:
                        raise ValueError("prepared_frame_damaged")
                return data
            probe = json.loads(command(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
                                        "frame=best_effort_timestamp_time", "-of", "json", str(source)]))
            pts = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
            overview, dense = evidence_indices(pts, settings)
            selected = sorted(set(overview) | set(dense)); frames = folder/"frames"; frames.mkdir(exist_ok=True)
            expression = "+".join(f"eq(n\\,{i})" for i in selected)
            command(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(source), "-vf", "select="+expression,
                     "-fps_mode", "passthrough", "-q:v", "2", "-start_number", "0", "-y", str(frames/"%04d.jpg")])
            entries = {i: dict(frame=i, pts=pts[i], path=str(frames/f"{n:04d}.jpg"), sha256=sha256(frames/f"{n:04d}.jpg")) for n, i in enumerate(selected)}
            data = dict(sample_id=sid, source=dict(path=str(source), sha256=row["source_sha256"]), pts=pts,
                        overview=[entries[i] for i in overview], dense=[dict(entries[i], burst=dense[i]) for i in sorted(dense)])
            atomic_json(cached, data); return data
        with ThreadPoolExecutor(max_workers=4) as pool:
            for data in pool.map(prepare_one, rows):
                prepared.append(data)
                atomic_json(root/"preparation.json", dict(completed=len(prepared), total=len(rows), updated_at=now()))
        atomic_json(root/"prepared.json", dict(count=len(prepared), rows=prepared, seconds=time.monotonic()-started, status="prepared",
                    model_executed=False, frame_sampling="4fps全范围+首中尾各12张连续原帧；保留原始PTS", created_at=now()))
        report(root)
    return {"prepared": len(prepared), "calls_planned": len(prepared)*len(operator.LANES), "model_executed": False}


def require_current(root):
    cfg = read_json(root/"input.json")
    if cfg["code_sha256"] != code_hash(cfg['settings']):
        raise ValueError("code_changed_use_frozen_code_or_new_output")
    for row in read_json(root/"prepared.json")["rows"]:
        if sha256(row["source"]["path"]) != row["source"]["sha256"]:
            raise ValueError("source_changed")
    return cfg


def signature(cfg, row, lane):
    evidence = row["dense"] if lane == "stability" else row["overview"]
    return digest(dict(code=cfg["code_sha256"], settings=cfg["settings"], source=row["source"]["sha256"], lane=lane, evidence=evidence))


def verified_result(root, cfg, row, lane):
    path = root/"samples"/row["sample_id"]/lane/"latest.json"
    if not path.exists():
        return None
    saved = read_json(path)
    if saved["signature"] != signature(cfg, row, lane):
        raise ValueError("checkpoint_input_changed")
    for item in saved["artifacts"]:
        if sha256(root/item["path"]) != item["sha256"]:
            raise ValueError("checkpoint_artifact_damaged")
    return saved["result"]


def run_one(root, cfg, row, lane):
    prior = verified_result(root, cfg, row, lane)
    if prior and prior["execution"] == "succeeded":
        return prior
    base = root/"samples"/row["sample_id"]/lane; base.mkdir(exist_ok=True)
    attempt = base/f"attempt_{len(list(base.glob('attempt_*')))+1:03d}"
    evidence = row["dense"] if lane == "stability" else row["overview"]
    operator, _ = modules(cfg['settings'])
    result = operator.inspect(evidence, lane, attempt, cfg["settings"]["model"], cfg["settings"])
    # 拼图是实际送给模型的证据，和原回复一起校验，不能只校验其文字清单。
    artifacts = [dict(path=str(p.relative_to(root)), sha256=sha256(p)) for p in sorted(attempt.iterdir())
                 if p.is_file() and p.suffix in {'.json','.jpg'}]
    atomic_json(base/"latest.json", dict(signature=signature(cfg, row, lane), artifacts=artifacts, result=result))
    return result


def preflight(root, cfg):
    client = SharedModelClient({**cfg["settings"]["model"], "max_retries": 0, "timeout_seconds": 15}, require_vision=False)
    probe = dict(created_at=now(), ready=False, scope="服务连通性；不是视频筛查结果")
    try:
        payload = dict(model=cfg["settings"]["model"]["model"], messages=[{"role": "user", "content": "Reply OK."}],
                       max_tokens=128, temperature=0, reasoning_effort="none")
        if payload["model"].startswith("Qwen"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        client.post(payload, {"phase": "connectivity_probe"})
        probe["ready"] = True
    except Exception as exc:
        code = str(exc)
        probe["error"] = code if code.replace("_", "").isalnum() and len(code) < 90 else type(exc).__name__
    probe["receipts"] = client.receipts
    history = root/"preflight_history"; history.mkdir(exist_ok=True)
    atomic_json(history/(str(uuid.uuid4())+".json"), probe); atomic_json(root/"preflight.json", probe)
    return probe


def lineage(root, cfg, run_id, event_type, manifest=None):
    from video2data.common.lineage.client import Outbox, make_event
    state = dict(run_id=run_id, namespace=cfg["namespace"], job_name=cfg['settings'].get('job_name',"画面指标复查-实体-相对运动-抖动"), batch_id=root.name,
                 code_sha256=cfg["code_sha256"], parameters=cfg["settings"], stage="visual_criteria",
                 input_dataset="原视频集合__"+sha256(root/"prepared.json")[:12],
                 processing_status="succeeded" if event_type == "COMPLETE" else "failed" if event_type == "FAIL" else "running")
    output = None
    if manifest:
        state.update(manifest_uri=manifest.as_uri(), manifest_sha256=sha256(manifest)); output="画面复查记录__"+sha256(manifest)[:12]
    # 只入持久化 outbox，不让血缘断连阻塞筛查。replay-lineage 单独补发。
    Outbox(root/"outbox", cfg["settings"]["lineage_endpoint"]).enqueue(make_event(state, event_type, output))


def run(root, workers=None):
    root = Path(root).resolve()
    with locked(root/".lock"):
        cfg = require_current(root); rows = read_json(root/"prepared.json")["rows"]
        operator, _ = modules(cfg['settings'])
        pending = [(r, l) for r in rows for l in operator.LANES if (verified_result(root, cfg, r, l) or {}).get("execution") != "succeeded"]
        previously_succeeded = len(rows)*len(operator.LANES)-len(pending)
        if not pending:
            report(root); return {"status": "already_complete", "calls": len(rows)*len(operator.LANES)}
        probe = preflight(root, cfg)
        if not probe["ready"]:
            atomic_json(root/"execution.json", dict(status="blocked", error=probe["error"], updated_at=now(), pending_calls=len(pending), model_screening_started=False))
            report(root); return {"status": "blocked", "error": probe["error"], "pending_calls": len(pending)}
        workers = workers or cfg["settings"]["workers"]
        if not 1 <= workers <= 32:
            raise ValueError("workers_must_be_between_one_and_thirty_two")
        run_id = str(uuid.uuid4()); started = time.monotonic()
        lineage(root, cfg, run_id, "START")
        atomic_json(root/"execution.json", dict(status="running", run_id=run_id, workers=workers, pid=os.getpid(), updated_at=now()))
        try:
            # 首条真实视觉调用先验证图像与结构化输出，避免不兼容时批量提交。
            first_row, first_lane = pending.pop(0)
            first = run_one(root, cfg, first_row, first_lane)
            report(root)
            if first["execution"] != "succeeded" and not previously_succeeded:
                lineage(root, cfg, run_id, "FAIL")
                atomic_json(root/"execution.json", dict(status="blocked", run_id=run_id, error="first_visual_call_failed", updated_at=now()))
                report(root); return {"status": "blocked", "error": first.get("error")}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_one, root, cfg, r, l) for r, l in pending]
                last_report = time.monotonic()
                for future in as_completed(futures):
                    future.result()
                    if time.monotonic()-last_report >= 10:
                        report(root); last_report = time.monotonic()
            data = report(root)
            status = "complete" if data["execution_counts"].get("succeeded", 0) == len(rows)*len(operator.LANES) else "partial"
            snapshot = root/("run_"+run_id+".json"); atomic_json(snapshot, data)
            lineage(root, cfg, run_id, "COMPLETE" if status == "complete" else "FAIL", snapshot if status == "complete" else None)
            atomic_json(root/"execution.json", dict(status=status, run_id=run_id, seconds=time.monotonic()-started, updated_at=now(), workers=workers))
            report(root); return {"status": status, "execution_counts": data["execution_counts"]}
        except BaseException:
            lineage(root, cfg, run_id, "ABORT")
            atomic_json(root/"execution.json", dict(status="interrupted", run_id=run_id, updated_at=now()))
            report(root); raise


def report(root):
    """页面读取真实记录；模型未运行时明确空着，不能用旧判断顶替。"""
    from collections import Counter
    root = Path(root).resolve(); cfg = read_json(root/"input.json")
    operator, stats = modules(cfg['settings'])
    prepared = {r["sample_id"]: r for r in read_json(root/"prepared.json")["rows"]} if (root/"prepared.json").exists() else {}
    counts = Counter(); rows = []
    for human in cfg["rows"]:
        sid = human["sample_id"]; source = prepared.get(sid)
        results = {}
        for lane in operator.LANES:
            result = verified_result(root, cfg, source, lane) if source else None
            results[lane] = result or dict(execution="not_executed", judgment=None)
            counts[results[lane]["execution"]] += 1
        row = dict(human, results=results, **stats.compare(human, results), source=source["source"] if source else None,
                   pts=source["pts"] if source else [], evidence={l: (source["dense"] if l == "stability" else source["overview"]) if source else [] for l in operator.LANES})
        rows.append(row)
    data = dict(updated_at=now(), excluded=cfg["excluded"], rows=rows, execution_counts=dict(counts), summary=stats.evaluate(rows),
                lanes={l: v[0] for l, v in operator.LANES.items()}, execution=read_json(root/"execution.json") if (root/"execution.json").exists() else {"status": "prepared"},
                preflight=read_json(root/"preflight.json") if (root/"preflight.json").exists() else None)
    atomic_json(root/"index.json", data)
    if cfg['settings'].get('operator') == 'feedback_criteria':
        # 由 feedback_review 生成和历史版一致的页面，避免再引入一套前端。
        return data
    template = page_path("visual_criteria.html").read_text()
    # 安全内嵌 JSON，不把标注文本当 HTML 执行；视频与原帧用本地相对链接。
    display = json.loads(json.dumps(data))
    media = root/"media"; media.mkdir(exist_ok=True)
    for row in display["rows"]:
        if row["source"]:
            link = media/row["source_filename"]
            if not link.exists(): link.symlink_to(row["source"]["path"])
            row["video"] = "media/"+row["source_filename"]
        for evidence in row["evidence"].values():
            for item in evidence: item["url"] = str(Path(item["path"]).relative_to(root))
    (root/"index.html").write_text(template.replace("__DATA__", json.dumps(display, ensure_ascii=False).replace("<", "\\u003c")))
    return data


def verify(root):
    root = Path(root).resolve(); cfg = require_current(root); errors = []; checked = 0
    operator, _ = modules(cfg['settings'])
    rows = read_json(root/"prepared.json")["rows"]
    for row in rows:
        for lane in operator.LANES:
            try:
                saved = verified_result(root, cfg, row, lane)
                if not saved or saved["execution"] != "succeeded":
                    errors.append(dict(sample_id=row["sample_id"], lane=lane, error="model_not_succeeded")); continue
                latest = read_json(root/"samples"/row["sample_id"]/lane/"latest.json")
                response_path = next(root/a["path"] for a in latest["artifacts"] if a["path"].endswith("/response.json"))
                parsed = operator.parse(read_json(response_path)["choices"][0]["message"]["content"], lane, row["dense"] if lane == "stability" else row["overview"])
                if parsed != saved["judgment"]: raise ValueError("raw_response_result_mismatch")
                checked += 1
            except (ValueError, OSError, StopIteration) as exc:
                errors.append(dict(sample_id=row["sample_id"], lane=lane, error=type(exc).__name__))
    result = dict(passed=not errors, checked_calls=checked, expected_calls=len(rows)*len(operator.LANES), errors=errors,
                  semantic_accuracy_verified=False, lineage_query_verified=False, scope="输入、证据、原回答与解析记录；血缘回查和人工正确性另验")
    atomic_json(root/"verification.json", result); return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "resume", "report", "verify", "replay-lineage"])
    parser.add_argument("--root", required=True); parser.add_argument("--human"); parser.add_argument("--videos")
    parser.add_argument("--settings", default=str(DEFAULT)); parser.add_argument("--workers", type=int); parser.add_argument("--ask-key", action="store_true")
    parser.add_argument("--task", choices=["visual_criteria", "feedback_criteria"], default="visual_criteria")
    args = parser.parse_args()
    if args.ask_key and not os.environ.get("PIPELINE_MODEL_API_KEY"):
        import getpass
        os.environ["PIPELINE_MODEL_API_KEY"] = getpass.getpass("模型 API Key（不回显、不保存）: ")
    if args.action == "prepare": result = prepare(args.root, args.human, args.videos, args.settings, args.task)
    elif args.action in {"run", "resume"}: result = run(args.root, args.workers)
    elif args.action == "report": result = report(args.root)["summary"]
    elif args.action == "verify": result = verify(args.root)
    else:
        from video2data.common.lineage.client import Outbox
        cfg = read_json(Path(args.root)/"input.json"); result = Outbox(Path(args.root)/"outbox", cfg["settings"]["lineage_endpoint"]).drain()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
