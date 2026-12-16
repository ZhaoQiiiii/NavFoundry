


from pathlib import Path

from video2data.shared.storage.local import atomic_json, check_files, read_json, sha256

from video2data.shared.tasks.annotation.task_annotate.semantic_gate import assess, VERSION


def screen_rows(rows, folder):
    """Run as its own stage in both a new pipeline and a derived publication."""
    from video2data.shared.tasks.annotation.vlm_caption import unit_reference
    folder.mkdir(parents=True, exist_ok=True)
    for row in rows:
        reference = row["source"].get("instruction") or row["source"].get("reference_caption")
        records = []
        for result in row.get("caption", {}).get("results", []):
            result["screening"] = assess(result, reference)
            records.append({**unit_reference(result), **result["screening"]})
        row["semantic_gate"] = dict(execution="succeeded" if records else "blocked",
            reason=None if records else "no_model_result_to_screen", version=VERSION,
            results=records, model_called=False, training_eligible=False)
        atomic_json(folder/(row["sample_id"]+".json"), row["semantic_gate"])
    return rows


def verify_screening(folder, rows, config):
    """Recompute guards from immutable raw responses, not successful flags."""
    from video2data.shared.tasks.annotation.vlm_caption import parse_annotation, unit_id, unit_reference
    findings = []
    counts = {"consistent": 0, "inconsistent": 0, "uncertain": 0}
    checked = 0
    for row in rows:
        ref = row["source"].get("instruction") or row["source"].get("reference_caption")
        for r in row.get("caption", {}).get("results", []):
            if not r.get("screening"):
                raise ValueError("semantic_screening_missing")
            if r["execution"] == "succeeded":
                base = folder/row["caption"]["artifact_dir"]/unit_id(r)
                ids = [e["source_frame_index"] for e in r["evidence"]]
                observation = parse_annotation(read_json(base/"observation_response.json")["raw"], ids)
                if observation != r["observation"]:
                    raise ValueError("raw_observation_changed")
                if (base/"comparison_response.json").exists():
                    comparison = parse_annotation(read_json(base/"comparison_response.json")["raw"], ids, True)
                    if comparison != r["comparison"]:
                        raise ValueError("raw_comparison_changed")
                if config.get('qwen',{}).get('visual_audit',{}).get('enabled'):
                    from video2data.shared.tasks.annotation.vlm_caption import visual_audit
                    audit=r.get('visual_audit') or {}
                    if audit.get('execution')!='succeeded' or not audit.get('passes'):
                        raise ValueError('visual_audit_evidence_missing')
                    if r.get('reference_requirements')!=visual_audit.task_requirements(row['source']):
                        raise ValueError('visual_audit_task_contract_changed')
                    for p in audit['passes']:
                        saved=read_json(base/(p['phase']+'_request.json'))
                        if saved['input']['evidence']!=p['evidence']:
                            raise ValueError('visual_audit_evidence_changed')
                        actual=visual_audit.parse(read_json(base/(p['phase']+'_response.json'))['raw'],
                            [e['source_frame_index'] for e in p['evidence']])
                        if actual!=p['result']:raise ValueError('visual_audit_response_changed')
                        calls=[c for c in read_json(base/'responses.json') if c.get('phase')==p['phase']]
                        if not calls or calls[-1]['response']['choices'][0]['message']['content']!=read_json(base/(p['phase']+'_response.json'))['raw']:
                            raise ValueError('visual_audit_call_receipt_missing')
                    if visual_audit.summarize(audit['passes'])!=audit:
                        raise ValueError('visual_audit_summary_changed')
            actual = assess(r, ref)
            if actual != r["screening"]:
                raise ValueError("semantic_screening_not_reproducible")
            checked += 1
            counts[actual["effective_decision"]] += 1
            if actual["findings"]:
                findings.append(dict(sample_id=row["sample_id"], **unit_reference(r),
                    codes=[f["code"] for f in actual["findings"]]))
    upstream = config.get("upstream")
    reused = bool(upstream) and config.get('execution_mode')=='derived_semantic_rescreen'
    if reused:
        source = Path(config["root"])/"published"/upstream["dataset_version"]
        if sha256(source/"dataset_manifest.json") != upstream["manifest_sha256"]:
            raise ValueError("upstream_manifest_changed")
        original = read_json(source/"dataset_manifest.json")
        check_files(source, original["files"])
        # Every reused artifact, including raw Qwen outputs, stays byte-identical.
        check_files(folder, [f for f in original["files"] if f["path"].startswith("artifacts/")])
    return dict(passed=True, checked_segments=checked, effective_decisions=counts,
        guarded_segments=findings, upstream_artifacts_unchanged=reused,
        scope="gate_correctness_not_video_semantic_ground_truth")

