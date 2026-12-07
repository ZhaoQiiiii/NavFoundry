"""Read-only source registration and bounded, CRC-checked ZIP extraction."""
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

from video2data.tasks.ros_reader import ReviewReader, definition_status
from video2data.common.storage.local import atomic_json, digest, sha256, read_json, locked, fsync_dir, safe_child
from video2data.tasks.base import DataError


def file_record(path):
    path = Path(path)
    if path.is_symlink():
        raise DataError("source_symlink_not_allowed")
    before = path.stat()
    checksum = sha256(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise DataError("source_changed_during_read")
    return {"asset_id": "asset_" + checksum, "source_uri": path.resolve().as_uri(),
            "sha256": checksum, "size": after.st_size, "format": path.suffix.lower(),
            "readonly": True}


def unpack(source, root, checksum):
    target = Path(root) / "cache" / "extracted" / checksum
    with locked(target.parent / (checksum + ".lock")):
        target.mkdir(parents=True, exist_ok=True)
        index = target / "extraction.json"
        if index.exists():
            records = read_json(index)
            if records["archive_sha256"] == checksum:
                p = safe_child(target, records["bag_path"])
                if p.is_file() and sha256(p) == records["bag_sha256"]:
                    return p
        with zipfile.ZipFile(source) as archive:
            members = archive.infolist()
            if len(members) > 512 or sum(m.file_size for m in members) > 20 * 1024**3:
                raise DataError("archive_limits_exceeded")
            bags, names = [], set()
            for m in members:
                p = PurePosixPath(m.filename)
                if p.is_absolute() or ".." in p.parts or "\\" in m.filename or stat.S_ISLNK(m.external_attr >> 16):
                    raise DataError("unsafe_archive_member")
                if m.filename in names:
                    raise DataError("duplicate_archive_member")
                names.add(m.filename)
                if not m.is_dir() and "__MACOSX" not in p.parts and p.suffix.lower() == ".bag":
                    bags.append(m)
            if len(bags) != 1:
                raise DataError("single_bag_episode_required")
            # Check CRC for every member, including non-bag sidecars.
            if archive.testzip() is not None:
                raise DataError("archive_crc_failed")
            member = bags[0]
            dest = safe_child(target, member.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".extract-", dir=dest.parent)
            try:
                with os.fdopen(fd, "wb") as out, archive.open(member) as inp:
                    shutil.copyfileobj(inp, out, 4 * 1024**2)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp, dest)
                fsync_dir(dest.parent)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            atomic_json(index, {"archive_sha256": checksum, "bag_path": member.filename,
                                "bag_sha256": sha256(dest)})
            return dest


def inspect_bag(path):
    try:
        with ReviewReader([Path(path)]) as reader:
            topics = [{"connection_id": c.id, "topic": c.topic, "type": c.msgtype,
                       "message_count": c.msgcount, **definition_status(c)} for c in reader.connections]
            counts = {c.id: 0 for c in reader.connections}
            first, last = None, None
            for c, ts, _ in reader.messages():
                if last is not None and ts < last:
                    raise DataError("bag_record_time_reversal")
                counts[c.id] += 1
                first = ts if first is None else first
                last = ts
            if first is None or any(counts[c.id] != c.msgcount for c in reader.connections):
                raise DataError("bag_index_incomplete")
            return {"topics": topics, "message_count": sum(counts.values()),
                    "start_ns": first, "end_ns": last, "time_basis": "bag_record",
                    "validation": "full_message_traversal", "deserialization_scope": "selected_pointcloud_topic"}
    except DataError:
        raise
    except Exception as exc:
        raise DataError("bag_unreadable_or_index_incomplete") from exc


def acquire(config):
    config.check_environment()
    source = file_record(config.source)
    if config.expected_sha256 and source["sha256"] != config.expected_sha256:
        raise DataError("source_hash_mismatch")
    if config.source.suffix.lower() == ".zip":
        bag = unpack(config.source, config.root, source["sha256"])
    elif config.source.suffix.lower() == ".bag":
        bag = config.source
    else:
        raise DataError("unsupported_source_format")
    bag_asset = file_record(bag)
    info = inspect_bag(bag)
    assets = [source] if source["asset_id"] == bag_asset["asset_id"] else [source, bag_asset]
    if len(assets) == 2:
        bag_asset["extracted_from"] = source["asset_id"]
    episode_id = "episode_" + digest({"bag_sha256": bag_asset["sha256"], "association": "single_bag"})
    episode = {"schema_version": "1.0", "episode_id": episode_id, "mission_id": None,
               "asset_ids": [a["asset_id"] for a in assets], "bag_asset_id": bag_asset["asset_id"],
               "association": "single_bag_review_sample", "modalities": info["topics"],
               "time_range_ns": [info["start_ns"], info["end_ns"]],
               "coordinate_frames": {"status": "unverified"}, "calibration": {"status": "unverified"},
               "synchronization": "not_performed", "quality_status": "needs_review"}
    return {"sample_id": episode_id, "episode_id": episode_id, "source_uri": source["source_uri"],
            "is_valid": True, "invalid_reason": [], "acquisition_info": info,
            "asset_manifest": {"schema_version": "1.0", "assets": assets},
            "episode_manifest": episode, "bag_path": str(bag), "bag_asset": bag_asset,
            "source_sha256": source["sha256"], "training_eligible": False,
            "usage_eligibility": {"review": "passed", "video_wm": "blocked", "geometry_wm": "blocked", "action_wma": "blocked"}}
