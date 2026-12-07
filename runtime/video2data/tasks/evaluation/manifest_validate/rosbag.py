"""Verifier reopens files and source bag; never trusts processing success flags."""
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np
import jsonschema
from PIL import Image
from video2data.tasks.ros_reader import ReviewReader
from video2data.common.storage.local import check_files, read_json, local_path, sha256, inventory, digest
from video2data.common.lineage.client import query_run, query_graph, query_dataset_version, Outbox, clean_error, utc_now
from video2data.tasks.base import DataError
from video2data.tasks.processing import xyz_from_cloud


def require(condition, code):
    if not condition:
        raise DataError(code)


def verify_files(path, config, source_check=True):
    root = Path(path)
    manifest = read_json(root / "dataset_manifest.json")
    schemas = Path(__file__).resolve().parents[3]/"schemas"
    for name in ("asset_manifest", "episode_manifest", "dataset_manifest"):
        jsonschema.validate(read_json(root/(name+".json")),read_json(schemas/(name+".schema.json")))
    require(manifest["purpose"] == "review" and manifest["training_eligible"] is False, "training_gate_invalid")
    check_files(root, manifest["files"])
    actual = {r["path"] for r in inventory(root)} - {"dataset_manifest.json"}
    require(actual == {r["path"] for r in manifest["files"]}, "unexpected_or_missing_files")
    rows = [json.loads(line) for line in (root / "frame_mapping.jsonl").read_text().splitlines()]
    geometry = read_json(root / "geometry.json")
    assets = read_json(root / "asset_manifest.json")["assets"]
    episode = read_json(root / "episode_manifest.json")
    n, g = manifest["frame_count"], geometry["grid"]
    require(n > 0 and n == len(rows), "mapping_length_mismatch")
    require(manifest["episode_id"] == episode["episode_id"], "episode_mismatch")
    require(manifest["run_id"] == geometry["run_id"], "run_mismatch")
    require(manifest["code_sha256"] == geometry["code_sha256"], "code_identity_mismatch")
    code_manifest=read_json(root/"code_manifest.json")
    require(digest(code_manifest)==manifest["code_sha256"],"code_manifest_digest_mismatch")
    with zipfile.ZipFile(root/"code_bundle.zip") as bundle:
        import hashlib
        require(set(bundle.namelist())=={r["path"] for r in code_manifest},"code_bundle_inventory_mismatch")
        for record in code_manifest:
            require(hashlib.sha256(bundle.read(record["path"])).hexdigest()==record["sha256"],"code_bundle_hash_mismatch")
    require([r["output_frame"] for r in rows] == list(range(n)), "frame_order_mismatch")
    require(all(rows[i]["record_ns"] < rows[i+1]["record_ns"] for i in range(n-1)), "mapping_time_not_increasing")
    require([r["source_message_index"] for r in rows] == list(range(0, n*geometry["stride"], geometry["stride"])), "message_index_mismatch")
    with np.load(root / "bev.npz", allow_pickle=False) as data:
        for field in ("count", "min_height", "max_height", "valid_mask"):
            require(data[field].shape == (n, g, g), "array_shape_mismatch")
        require(data["count"].dtype == np.uint32 and data["valid_mask"].dtype == bool, "array_dtype_mismatch")
        mask = data["valid_mask"]
        require(np.array_equal(mask, data["count"] > 0), "mask_count_mismatch")
        require(np.isnan(data["min_height"][~mask]).all() and np.isnan(data["max_height"][~mask]).all(), "unknown_cells_not_nan")
        require(np.isfinite(data["min_height"][mask]).all() and np.isfinite(data["max_height"][mask]).all(), "height_nonfinite")
        require((data["min_height"][mask] <= data["max_height"][mask]).all(), "height_order_invalid")
        for field in ("record_ns", "header_ns"):
            require(np.array_equal(data[field], np.array([r[field] for r in rows], dtype=np.int64)), "timestamp_array_mismatch")
        for i, row in enumerate(rows):
            require(int(data["count"][i].sum()) == row["points_in_view"], "point_count_mismatch")
            with Image.open(root / "frames" / f"frame_{i:04d}.png") as img:
                require(img.size == (g, g), "png_size_mismatch")
                img.verify()
        if source_check:
            for asset in assets:
                p = local_path(asset["source_uri"])
                require(p.stat().st_size == asset["size"] and sha256(p) == asset["sha256"], "source_integrity_failed")
            bag_asset = next(a for a in assets if a["asset_id"] == episode["bag_asset_id"])
            needed = {r["source_message_index"]: r for r in rows}
            checked = 0
            with ReviewReader([local_path(bag_asset["source_uri"])]) as reader:
                connections = [c for c in reader.connections if c.topic == geometry["source_topic"]]
                require(bool(connections), "source_topic_missing")
                for i, (c, ts, raw) in enumerate(reader.messages(connections=connections)):
                    if i not in needed:
                        continue
                    row = needed[i]
                    msg = reader.deserialize(raw, c.msgtype)
                    header = int(msg.header.stamp.sec)*10**9 + int(msg.header.stamp.nanosec)
                    require(row["record_ns"] == ts and row["header_ns"] == header, "source_time_mapping_mismatch")
                    require(row["source_asset_id"] == bag_asset["asset_id"] and row["episode_id"] == episode["episode_id"], "source_identity_mismatch")
                    require(row["frame_id"] == msg.header.frame_id == geometry["frame_id"], "source_frame_mismatch")
                    # Independent histogram implementation, not the renderer.
                    xyz = xyz_from_cloud(msg)
                    low = np.array(geometry["center_xy"]) - geometry["span_native_units"]/2
                    cells = np.floor((xyz[:,:2]-low)/(geometry["span_native_units"]/g)).astype(np.int64)
                    cells = cells[((cells>=0)&(cells<g)).all(axis=1)]
                    reference = np.zeros((g,g), np.uint32)
                    for x,y in cells:
                        reference[y,x] += 1
                    require(np.array_equal(reference, data["count"][row["output_frame"]]), "source_geometry_count_mismatch")
                    require(len(xyz) == row["finite_points"], "source_finite_count_mismatch")
                    checked += 1
                    if checked == n:
                        break
            require(checked == n, "source_mapping_incomplete")
    probe = subprocess.run([config.ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=codec_name,width,height,nb_read_frames,r_frame_rate,pix_fmt",
                            "-of", "json", str(root/"preview.mp4")], capture_output=True, text=True, check=True)
    streams = json.loads(probe.stdout)["streams"]
    require(len(streams)==1, "preview_stream_missing")
    stream = streams[0]
    require(int(stream["nb_read_frames"])==n and stream["width"]==g and stream["height"]==g, "preview_frames_mismatch")
    require(stream["r_frame_rate"]=="10/1" and stream["codec_name"]=="h264" and stream["pix_fmt"]=="yuv420p", "preview_profile_mismatch")
    decode = subprocess.run([config.ffmpeg,"-v","error","-i",str(root/"preview.mp4"),"-f","null","-"],
                            capture_output=True, text=True)
    require(decode.returncode==0 and not decode.stderr.strip(), "preview_decode_failed")
    return {"passed": True, "frame_count": n, "source_rechecked": source_check,
            "file_count": len(manifest["files"]), "manifest_sha256": sha256(root/"dataset_manifest.json")}


def verify_lineage(state, endpoint):
    run = query_run(endpoint, state["run_id"])
    graph = query_graph(endpoint, state["namespace"], state["job_name"])
    require(str(run["id"]) == state["run_id"] and run["state"] == "COMPLETED", "lineage_run_not_completed")
    job = run["jobVersion"]
    require(job["namespace"] == state["namespace"] and job["name"] == state["job_name"], "lineage_job_mismatch")
    for field, name in (("inputDatasetVersions",state["input_dataset"]), ("outputDatasetVersions",state["output_dataset"])):
        values = run.get(field, [])
        require(len(values)==1, "lineage_run_dataset_count_mismatch")
        identity=values[0]["datasetVersionId"]
        require(identity["namespace"]==state["namespace"] and identity["name"]==name, "lineage_run_dataset_mismatch")
    facet = run.get("facets",{}).get("drone_execution",{})
    require(facet.get("code_sha256")==state["code_sha256"] and facet.get("manifest_uri")==state["manifest_uri"]
            and facet.get("parameters_sha256")==digest(state["parameters"]), "lineage_facet_mismatch")
    output_version=query_dataset_version(endpoint,run["outputDatasetVersions"][0]["datasetVersionId"])
    input_version=query_dataset_version(endpoint,run["inputDatasetVersions"][0]["datasetVersionId"])
    require(output_version.get("createdByRun",{}).get("id")==state["run_id"],"lineage_output_producer_mismatch")
    manifest_facet=output_version.get("facets",{}).get("drone_manifest",{})
    require(manifest_facet.get("manifest_sha256")==state["manifest_sha256"] and
            manifest_facet.get("manifest_uri")==state["manifest_uri"],"lineage_manifest_hash_mismatch")
    ids = {node["id"] for node in graph["graph"]}
    expected = {f"job:{state['namespace']}:{state['job_name']}",
                f"dataset:{state['namespace']}:{state['input_dataset']}",
                f"dataset:{state['namespace']}:{state['output_dataset']}"}
    job_id=f"job:{state['namespace']}:{state['job_name']}"
    input_id=f"dataset:{state['namespace']}:{state['input_dataset']}"
    output_id=f"dataset:{state['namespace']}:{state['output_dataset']}"
    edges={(edge["origin"],edge["destination"]) for node in graph["graph"]
           for field in ("inEdges","outEdges") for edge in node.get(field,[])}
    require(job_id in ids,"lineage_graph_job_missing")
    job_node=next(node for node in graph["graph"] if node["id"]==job_id)
    graph_is_selected_run=job_node.get("data",{}).get("latestRun",{}).get("id")==state["run_id"]
    if graph_is_selected_run:
        require(expected <= ids, "lineage_graph_nodes_missing")
        require({(input_id,job_id),(job_id,output_id)} <= edges, "lineage_graph_edges_missing")
    # Marquez 0.50's /lineage is a latest-job graph, not a historical-run graph.
    # Historical evidence comes from exact Run + input/output Version endpoints,
    # including the output's createdByRun and immutable Manifest facet.
    return {"passed": True, "run": run, "input_version":input_version,"output_version":output_version,
            "graph": graph,"graph_is_selected_run":graph_is_selected_run,
            "scope": "exact_run_and_dataset_versions; graph_is_latest_job_snapshot"}


def verify_run(config, run_dir, source_check=True):
    state = read_json(Path(run_dir)/"state.json")
    result = {"checked_at": utc_now(), "run_id": state["run_id"], "passed": False,
              "processing_status": state["processing_status"], "training_eligible": False}
    try:
        require(state.get("manifest_uri") is not None, "publication_missing")
        result["files"] = verify_files(local_path(state["manifest_uri"]).parent, config, source_check)
        require(result["files"]["manifest_sha256"]==state["manifest_sha256"], "publication_manifest_changed")
        result["lineage"] = verify_lineage(state, config.endpoint)
        require(Outbox(Path(run_dir)/"outbox",config.endpoint).pending==0, "lineage_events_pending")
        result["passed"] = True
    except Exception as exc:
        result["error"] = clean_error(exc)
    return result
