"""Source-neutral extension: do not change historical bag-only contracts."""
import jsonschema


def validate_bundle(assets, episodes, segments, dataset):
    for value in (assets, episodes, segments, dataset):
        jsonschema.validate(value, {"type": "object", "required": ["schema_version"]})
    for asset in assets["assets"]:
        jsonschema.validate(asset, {"type": "object", "required": ["asset_id", "source_uri", "sha256", "size", "origin_url", "license"],
            "properties": {"sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"}, "readonly": {"const": True}}})
    asset_ids = {row["asset_id"] for row in assets["assets"]}
    episode_ids = set()
    for episode in episodes["episodes"]:
        jsonschema.validate(episode, {"type": "object", "required": ["episode_id", "source_asset_id", "modalities", "is_valid", "invalid_reason", "training_eligible"],
            "properties": {"is_valid": {"type": "boolean"}, "training_eligible": {"const": False}}})
        if episode["source_asset_id"] not in asset_ids:
            raise ValueError("episode_source_asset_missing")
        episode_ids.add(episode["episode_id"])
    segment_ids = set()
    for segment in segments["segments"]:
        if segment["episode_id"] not in episode_ids or segment["end_ns"] <= segment["start_ns"]:
            raise ValueError("invalid_segment_parent_or_range")
        segment_ids.add(segment["segment_id"])
    if set(dataset["episode_ids"]) != episode_ids or set(dataset["segment_ids"]) != segment_ids:
        raise ValueError("dataset_membership_mismatch")
    if dataset["split"] != "review_only" or dataset["training_eligible"] is not False:
        raise ValueError("poc_not_eligible_for_training")
    return True
