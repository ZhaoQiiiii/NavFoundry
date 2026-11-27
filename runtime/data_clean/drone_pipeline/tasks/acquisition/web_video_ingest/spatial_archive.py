# Retained from the verified 2026-10-16 source adapter; no credentials embedded.
#!/usr/bin/env python3
"""Bounded official-prefix join: collect annotations, then find one matching video.

Credentials are accepted on stdin by the reused Client only. They are never
persisted. This script neither accepts repository terms nor reads old tokens.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np

from . import spatial_http as core

MIB = 1024 * 1024
ANNOTATION_PREFIX_CAP = 32 * MIB
VIDEO_PREFIX_CAP = 160 * MIB
DECOMPRESSED_CAP = 256 * MIB
SIDECAR_CAP = 4 * MIB
CANDIDATE_STORAGE_CAP = 64 * MIB
REQUIRED = {"caption", "indexes", "pose", "intrinsics"}
MAX_MEMBERS = 20000


def write_atomic(path, data, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(data).digest():
            raise ValueError("IMMUTABLE_SOURCE_CONFLICT")
        return
    tmp = path.with_name(path.name + ".pending-" + uuid.uuid4().hex)
    try:
        with tmp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(data).digest():
                    raise ValueError("IMMUTABLE_SOURCE_CONFLICT")
        else:
            os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json(path, data):
    write_atomic(path, json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clip_from_annotation(member):
    for part in reversed(PurePosixPath(member).parts[:-1]):
        try:
            uuid.UUID(part)
            return part
        except ValueError:
            pass
    return None


def source_record(root, kind, archive, commit, member, payload, etag, clip):
    relative = core.safe_member_path(member.name)
    path = root / kind / Path(*relative.parts)
    write_atomic(path, payload, immutable=True)
    route = "/datasets/" + core.REPO + "/resolve/" + commit + "/" + urllib.parse.quote(archive["path"], safe="/")
    return {"path": str(path), "role": core.role_for(member.name), "clip_id": clip,
            "group_id": PurePosixPath(archive["path"]).name.removesuffix(".tar.gz"),
            "source_url": core.HOST + route + "#member=" + urllib.parse.quote(member.name, safe="/"),
            "origin_archive_url": core.HOST + route, "source_repo_path": archive["path"],
            "member_path": member.name, "source_version": commit, "archive_etag": etag,
            "archive_size": archive.get("size"), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "member_size_verified": len(payload) == member.size,
            "archive_integrity": "partial prefix only; whole archive SHA and whole gzip CRC NOT verified",
            "dataset": "SpatialVID-HQ", "source_kind": "official_gated_dataset",
            "license": "CC-BY-NC-SA-4.0", "license_evidence": core.HOST + "/datasets/" + core.REPO + "/blob/" + commit + "/README.md",
            "training_eligible": False, "usage": "authorized review-only pipeline validation; no commercial training admission"}


def read_member(tar, member, cap):
    if member.size > cap or member.size < 0:
        raise ValueError("CANDIDATE_MEMBER_SIZE_CAP")
    stream = tar.extractfile(member)
    data = bytearray()
    while len(data) < member.size:
        block = stream.read(min(65536, member.size - len(data)))
        if not block:
            raise ValueError("TRUNCATED_ARCHIVE_MEMBER")
        data.extend(block)
    return bytes(data)


def candidate_valid(rows):
    """Validate native sidecar structure only, never infer/repair or admit training."""
    if set(rows) != REQUIRED:
        return False
    try:
        caption = json.loads(Path(rows["caption"]["path"]).read_bytes())
        if not isinstance(caption, dict) or not caption:
            return False
        indexes, declared_total = [], None
        for line in Path(rows["indexes"]["path"]).read_text().splitlines():
            if not line.strip():
                continue
            if line.lstrip().startswith("#"):
                declaration = re.fullmatch(r"\s*#\s*total\s+(\d+)\s+indexes\s*", line, re.IGNORECASE)
                if declaration:
                    total = int(declaration.group(1))
                    if declared_total is not None and total != declared_total:
                        return False
                    declared_total = total
                continue
            parts = line.split()
            if len(parts) != 2:
                return False
            index = int(parts[1])
            if index < 0 or (indexes and index <= indexes[-1]):
                return False
            indexes.append(index)
        if declared_total is not None and declared_total != len(indexes):
            return False
        poses = np.load(rows["pose"]["path"], allow_pickle=False)
        intrinsic = np.load(rows["intrinsics"]["path"], allow_pickle=False)
        return bool(indexes and poses.shape == (len(indexes), 7) and intrinsic.shape == (len(indexes), 4)
                    and np.isfinite(poses).all() and np.isfinite(intrinsic).all()
                    and np.all(np.abs(np.linalg.norm(poses[:, 3:], axis=1) - 1) <= .02)
                    and np.all(intrinsic[:, :2] > 0))
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError):
        return False


def open_prefix(client, commit, archive, cap):
    route = "/datasets/" + core.REPO + "/resolve/" + commit + "/" + urllib.parse.quote(archive["path"], safe="/")
    response = client.opener.open(urllib.request.Request(core.HOST + route, headers=client.headers), timeout=40)
    wire = core.BoundedReader(response, client=client, cap=min(cap, core.TOTAL_CAP - client.total_bytes))
    decoded = core.BoundedReader(gzip.GzipFile(fileobj=wire), cap=DECOMPRESSED_CAP)
    return response, wire, decoded, tarfile.open(fileobj=decoded, mode="r|", bufsize=65536)


def safe_stage_error(error):
    if isinstance(error, urllib.error.HTTPError):
        return core.safe_http_failure(error)
    return {"error_type": type(error).__name__, "reason_code": "BOUNDED_PREFIX_STOPPED_OR_INVALID_MEMBER"}


def collect_annotations(client, commit, archive, cache, prefix_cap=ANNOTATION_PREFIX_CAP):
    checkpoint = cache / "candidate_manifest.json"
    candidates, issues = {}, []
    storage = 0
    if checkpoint.is_file():
        prior = json.loads(checkpoint.read_text())
        if prior.get("source_commit") != commit or prior.get("archive_path") != archive["path"]:
            raise ValueError("CANDIDATE_CACHE_SOURCE_IDENTITY_MISMATCH")
        for clip, rows in prior.get("candidates", {}).items():
            for role, row in rows.items():
                path = Path(row["path"])
                if not path.is_file() or path.is_symlink() or path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
                    raise ValueError("CANDIDATE_CACHE_INTEGRITY_FAILED")
                storage += row["bytes"]
            candidates[clip] = rows
        # Complete candidates are reusable after interruption without re-fetching annotation bytes.
        if any(candidate_valid(rows) for rows in candidates.values()):
            return candidates, {"cache_reused": True, "compressed_bytes_this_attempt": 0,
                                 "candidate_ids": len(candidates), "raw_candidate_bytes": storage}, prior.get("issues", [])
    before = client.total_bytes
    stats = {"cache_reused": False, "members_seen": 0, "candidate_sidecars_saved": 0}
    response = tar = wire = decoded = None
    def save_checkpoint():
        write_json(checkpoint, {"source_commit": commit, "archive_path": archive["path"], "candidates": candidates,
                               "issues": issues, "raw_candidate_bytes": storage, "archive_validation": "prefix_only_no_whole_gzip_crc"})
    try:
        response, wire, decoded, tar = open_prefix(client, commit, archive, prefix_cap)
        etag = response.headers.get("ETag")
        for count, member in enumerate(tar):
            stats["members_seen"] = count + 1
            if count >= MAX_MEMBERS:
                raise core.BudgetExceeded("ANNOTATION_MEMBER_SCAN_CAP")
            core.safe_member_path(member.name)
            if member.issym() or member.islnk():
                raise ValueError("ARCHIVE_LINK_MEMBER_REJECTED")
            if not member.isfile():
                continue
            role = core.role_for(member.name)
            clip = clip_from_annotation(member.name)
            if role not in REQUIRED or clip is None or member.size > SIDECAR_CAP:
                continue
            if storage + member.size > CANDIDATE_STORAGE_CAP:
                raise core.BudgetExceeded("CANDIDATE_STORAGE_CAP")
            payload = read_member(tar, member, SIDECAR_CAP)
            row = source_record(cache, "annotations", archive, commit, member, payload, etag, clip)
            existing = candidates.setdefault(clip, {}).get(role)
            if existing and existing["sha256"] != row["sha256"]:
                raise ValueError("AMBIGUOUS_SAME_CLIP_ROLE")
            if not existing:
                storage += row["bytes"]
                stats["candidate_sidecars_saved"] += 1
            candidates[clip][role] = row
            if not existing and stats["candidate_sidecars_saved"] % 32 == 0:
                save_checkpoint()
    except (core.BudgetExceeded, tarfile.TarError, EOFError, urllib.error.HTTPError, OSError, ValueError) as error:
        issues.append(safe_stage_error(error))
    finally:
        if tar:
            tar.close()
        if response:
            response.close()
        stats.update(compressed_bytes_this_attempt=client.total_bytes - before, candidate_ids=len(candidates),
                     decompressed_bytes=decoded.count if decoded else 0, raw_candidate_bytes=storage)
        save_checkpoint()
    return candidates, stats, issues
