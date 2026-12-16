#!/usr/bin/env python3
"""Fetch native consecutive TartanAir-V2 RGB-D ZIP members with an explicit payload budget.

No Hugging Face credentials are read. Source ZIPs are never downloaded wholesale.
"""
import argparse
import binascii
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import urllib.request
import zlib

BASE = "https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/AUTH_ac8533a83cff4d48bc8c608ad222d330/tartanair_v2/ArchVizTinyHouseDay/Data_easy/"
EPISODE = "ArchVizTinyHouseDay/Data_easy/P000"
BUDGET = 40_000_000
FORMAT_COMMIT = "158a6844d782942110967325ca3082f50ab2bfc7"


class RangeClient:
    def __init__(self):
        self.reserved_bytes = 0
        self.downloaded_bytes = 0
        self.lock = threading.Lock()

    def head(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            return {k.lower(): v for k, v in response.headers.items()}

    def get(self, url, start, end, etag):
        requested = end - start + 1
        with self.lock:
            if self.reserved_bytes + requested > BUDGET:
                raise ValueError("NETWORK_BUDGET_WOULD_EXCEED_CONFIGURED_CAP")
            self.reserved_bytes += requested
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "If-Match": etag})
        with urllib.request.urlopen(req, timeout=35) as response:
            expected_prefix = f"bytes {start}-{end}/"
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected_prefix):
                raise ValueError("SERVER_DID_NOT_HONOR_RANGE_NO_WHOLE_ZIP_READ")
            if int(response.headers.get("Content-Length", requested)) != requested:
                raise ValueError("UNEXPECTED_RANGE_LENGTH")
            output = bytearray()
            while len(output) < requested:
                data = response.read(min(65536, requested - len(output)))
                if not data:
                    raise ValueError("TRUNCATED_HTTP_RANGE")
                output.extend(data)
                with self.lock:
                    self.downloaded_bytes += len(data)
            return bytes(output)


def zip_directory(client, modality):
    url = BASE + modality + "_lcam_front.zip"
    headers = client.head(url)
    etag, size = headers["etag"], int(headers["content-length"])
    tail = client.get(url, max(0, size - 65536), size - 1, etag)
    offset = tail.rfind(b"PK\x05\x06")
    if offset < 0:
        raise ValueError("ZIP_END_DIRECTORY_NOT_FOUND")
    end = struct.unpack_from("<4s4H2LH", tail, offset)
    if end[3] != end[4] or end[5] > 2_000_000:
        raise ValueError("UNSUPPORTED_ZIP_DIRECTORY")
    directory = client.get(url, end[6], end[6] + end[5] - 1, etag)
    result, pos = {}, 0
    while pos < len(directory):
        row = struct.unpack_from("<4s6H3L5H2L", directory, pos)
        if row[0] != b"PK\x01\x02":
            raise ValueError("INVALID_ZIP_DIRECTORY_SIGNATURE")
        length, extra, comment = row[10:13]
        name = directory[pos + 46:pos + 46 + length].decode()
        result[name] = row
        pos += 46 + length + extra + comment
    return {"url": url, "etag": etag, "size": size, "last_modified": headers.get("last-modified"), "entries": result}


def fetch_member(client, archive, member, root):
    row = archive["entries"][member]
    method, crc, compressed, uncompressed, offset = row[4], row[7], row[8], row[9], row[-1]
    if uncompressed > 8_000_000 or compressed > 8_000_000:
        raise ValueError("MEMBER_TOO_LARGE_FOR_TINY_SAMPLE")
    path = root / member
    if Path(member).is_absolute() or ".." in Path(member).parts:
        raise ValueError("UNSAFE_MEMBER_PATH")
    if path.exists():
        raw = path.read_bytes()
    else:
        header = client.get(archive["url"], offset, offset + 29, archive["etag"])
        local = struct.unpack("<4s5H3L2H", header)
        if local[0] != b"PK\x03\x04":
            raise ValueError("INVALID_LOCAL_ZIP_HEADER")
        start = offset + 30 + local[-2] + local[-1]
        payload = client.get(archive["url"], start, start + compressed - 1, archive["etag"])
        if method == 8: raw = zlib.decompress(payload, -15)
        elif method == 0: raw = payload
        else: raise ValueError("UNSUPPORTED_ZIP_COMPRESSION")
    if len(raw) != uncompressed or binascii.crc32(raw) & 0xffffffff != crc:
        raise ValueError("ZIP_MEMBER_INTEGRITY_MISMATCH")
    digest = hashlib.sha256(raw).hexdigest()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".partial")
        with temporary.open("wb") as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        temporary.rename(path)
    role = "pose" if member.endswith(".txt") else ("depth" if "/depth_" in member else "rgb")
    item = {"path": str(path), "role": role, "source_url": archive["url"] + "#member=" + member,
            "origin_archive_url": archive["url"], "member_path": member,
            "archive_etag": archive["etag"], "archive_size": archive["size"],
            "archive_last_modified": archive["last_modified"], "crc32": f"{crc:08x}",
            "sha256": digest, "bytes": len(raw), "source_version": "etag:" + archive["etag"],
            "source_commit": None, "source_commit_note": "Object-store dataset versioned by ETag, not a Git commit",
            "format_reference_commit": FORMAT_COMMIT, "camera_id": "lcam_front", "episode_key": EPISODE,
            "dataset": "TartanAir-V2", "source_kind": "official_raw_simulation_dataset",
            "license": "CC-BY-4.0", "license_evidence": "https://theairlab.org/tartanair-dataset/",
            "modality_evidence": "https://tartanair.org/modalities.html", "training_eligible": False,
            "usage": "tiny native temporal RGB-D/pose pipeline validation; downstream training admission not performed",
            "timestamp_status": "native frame index; no invented camera FPS or wall-clock timestamps"}
    if role == "pose":
        lines = raw.decode().splitlines()
        item.update(pose_rows=len(lines), pose_columns=["x", "y", "z", "qx", "qy", "qz", "qw"],
                    pose_frame="NED", pose_transform_convention="native camera pose in world; no FLU conversion applied",
                    frame_index_mapping="row i matches native filename index i; complete original pose file preserved",
                    pose_evidence="https://github.com/castacks/tartanair_tools/blob/master/data_type.md")
    else:
        index = int(Path(member).name.split("_")[0])
        item.update(frame_index=index, pair_key=f"{index:06d}")
    if role == "depth":
        item.update(depth_encoding="OpenCV IMREAD_UNCHANGED BGRA uint8 HxWx4 reinterpreted as little-endian float32 HxW",
                    depth_units="m", depth_decode_evidence="https://tartanair.org/modalities.html#raw-depth-image")
    return item
