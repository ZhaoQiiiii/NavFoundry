"""Normalized Asset -> Episode -> Segment -> Dataset index alongside legacy files."""
import re
import uuid


def build_catalog(rows, version, run_id):
    assets, episodes, segments = {}, [], []
    for row in rows:
        for asset in row["register"].get("assets", []):
            assets.setdefault(asset["asset_id"], dict(asset))
        registered = row["register"]["execution"] == "succeeded"
        episodes.append({"episode_id":row["episode_id"], "sample_id":row["sample_id"],
            "source_asset_id":row["asset_id"] if registered else None, "registered":registered,
            "disposition":row["disposition"], "review_status":row["human_review_status"],
            "training_eligible":False})
        for segment in row["segments"].get("segments", []):
            segments.append({"segment_id":segment["segment_id"], "episode_id":row["episode_id"],
                "sample_id":row["sample_id"], "source_asset_id":row["asset_id"],
                "start_frame":segment["start_frame"], "end_frame_exclusive":segment["end_frame_exclusive"],
                "mapping":row["segments"]["artifact_dir"]+"/"+segment["mapping"], "training_eligible":False})
    catalog = {"schema_version":"catalog-1", "dataset_version":version, "run_id":run_id,
               "purpose":"review", "training_eligible":False, "assets":sorted(assets.values(),key=lambda x:x["asset_id"]),
               "episodes":sorted(episodes,key=lambda x:x["sample_id"]),
               "segments":sorted(segments,key=lambda x:(x["sample_id"],x["start_frame"]))}
    validate_catalog(catalog)
    return catalog


def validate_catalog(catalog):
    if catalog.get("schema_version") != "catalog-1" or catalog.get("training_eligible") is not False or catalog.get("purpose") != "review":
        raise ValueError("catalog_scope_invalid")
    uuid.UUID(catalog["run_id"])
    assets = {a["asset_id"]:a for a in catalog["assets"]}
    if len(assets) != len(catalog["assets"]):
        raise ValueError("catalog_duplicate_asset")
    for asset in assets.values():
        if not re.fullmatch(r"[a-f0-9]{64}",asset["sha256"]) or asset["asset_id"] != "asset_"+asset["sha256"]:
            raise ValueError("catalog_asset_identity_mismatch")
    samples = {e["sample_id"]:e for e in catalog["episodes"]}
    if len(samples) != len(catalog["episodes"]):
        raise ValueError("catalog_duplicate_sample")
    for episode in samples.values():
        if episode["registered"] and episode["source_asset_id"] not in assets:
            raise ValueError("catalog_episode_asset_missing")
    identities = set()
    for segment in catalog["segments"]:
        key = segment["sample_id"],segment["segment_id"]
        episode = samples.get(segment["sample_id"])
        if key in identities or not episode or segment["episode_id"] != episode["episode_id"] or segment["source_asset_id"] != episode["source_asset_id"]:
            raise ValueError("catalog_segment_parent_invalid")
        identities.add(key)
        if not 0 <= segment["start_frame"] < segment["end_frame_exclusive"] or segment["training_eligible"] is not False:
            raise ValueError("catalog_segment_range_invalid")
    return True
