"""Deterministic source-level train/validation/test splits.

Groups are assigned by a stable hash of seed and group id. Callers may freeze a
previous assignment so new groups never move existing samples between splits.
"""

import hashlib

SPLITS = ("train", "validation", "test")
DEFAULT_PROPORTIONS = {"train": 80, "validation": 10, "test": 10}
SPLITS_SCHEMA_VERSION = "source-splits-v1"


def split_for(seed, group_id, proportions):
    bucket = int(hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest(), 16) % 100
    if bucket < proportions["train"]:
        return "train"
    if bucket < proportions["train"] + proportions["validation"]:
        return "validation"
    return "test"


def assign_source_splits(source_groups, seed=0, existing_splits=None):
    frozen = {}
    if existing_splits:
        groups = existing_splits.get("groups") if isinstance(existing_splits.get("groups"), dict) else existing_splits
        for group_id, value in groups.items():
            split = value.get("split") if isinstance(value, dict) else value
            if split not in SPLITS:
                raise ValueError("invalid_existing_split")
            frozen[group_id] = split
    assigned, seen_samples, seen_sources = {}, set(), set()
    for group in source_groups:
        group_id = group.get("group_id")
        sample_ids = group.get("sample_ids")
        if not isinstance(group_id, str) or not group_id or group_id in assigned:
            raise ValueError("duplicate_source_group")
        if not isinstance(sample_ids, list) or not sample_ids:
            raise ValueError("invalid_source_group_samples")
        source_sha = group.get("source_sha256")
        if source_sha:
            if source_sha in seen_sources:
                raise ValueError("duplicate_source_group")
            seen_sources.add(source_sha)
        for sample_id in sample_ids:
            if sample_id in seen_samples:
                raise ValueError("duplicate_sample_in_source_groups")
            seen_samples.add(sample_id)
        assigned[group_id] = {
            "split": frozen.get(group_id) or split_for(
                seed, group_id, DEFAULT_PROPORTIONS),
            "sample_ids": list(sample_ids),
        }
    samples = {sample_id: info["split"] for info in assigned.values() for sample_id in info["sample_ids"]}
    counts = {split: sum(1 for value in samples.values() if value == split) for split in SPLITS}
    return {
        "schema_version": SPLITS_SCHEMA_VERSION,
        "seed": seed,
        "groups": assigned,
        "samples": samples,
        "counts": counts,
        "empty_splits": [split for split in SPLITS if counts[split] == 0],
        "frozen_group_ids": sorted(frozen),
        "normalization_scope": "train_only",
    }
