#!/usr/bin/env python3
"""Fetch three AU-AIR native frames and their real annotations on the server.

The official Drive ZIP supports HTTP byte ranges. Never downloads the image ZIP.
"""
import argparse
import hashlib
import io
import json
import pathlib
import re
import struct
import time
import zipfile
import zlib

import requests

ANN_ID = "1boGF0L6olGe_Nu7rd1R8N7YmQErCb0xA"
IMAGE_ID = "1pJ3xfKtHiTdysX5G3dxqKTdGESOBYCxJ"
BASE = "https://drive.usercontent.google.com/download"
OFFICIAL_PAGE = "https://github.com/bozcani/bozcani.github.io/blob/master/auairdataset.html"
LICENSE = "conflicting: official project CC-BY; annotation metadata BY-NC-SA-2.0 / BY-NC-2.0"


def write_license_audit(root):
    annotation = json.loads((root / "annotations.json").read_text())
    report_path = root / "source_manifest.json"
    report = json.loads(report_path.read_text())
    audit = {"status": "conflicting_requires_review", "project_page_declares": "CC-BY (version unspecified)",
             "project_page": OFFICIAL_PAGE, "original_annotation_licenses": annotation.get("licenses"),
             "sample_license_id_present": False, "commercial_training": "blocked_pending_authoritative_clarification"}
    report.update(license=LICENSE, rights_status="needs_review", license_audit=audit, status="downloaded")
    for entry in report["files"]:
        entry.update(license=LICENSE, rights_status="needs_review", license_audit=audit)
        if entry["role"] == "image":
            entry["episode_key"] = entry["flight_id"]
            entry["source_group_version"] = "AU-AIR-2019-official-drive-" + IMAGE_ID
        else:
            entry["role"] = "annotation"
            entry["source_format"] = "auair_native_annotation"
    # The three-row JSON is derived convenience only, not a fifth source asset.
    report["inputs"] = report["files"]
    report["derived_convenience_files"] = ["selected_annotations.json"]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


class BoundedDownload:
    def __init__(self, limit=70_000_000):
        self.total = 0
        self.limit = limit
        self.session = requests.Session()
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        self.session.mount('https://', HTTPAdapter(max_retries=Retry(total=3,connect=3,read=3,
            backoff_factor=1,allowed_methods={'GET'},status_forcelist=[429,502,503,504])))
        self.requests = []

    def fetch(self, file_id, start=None, end=None):
        url = BASE + "?id=" + file_id + "&export=download&confirm=t"
        headers = {}
        if start is not None:
            headers["Range"] = f"bytes={start}-{end}"
        response = self.session.get(url, headers=headers, timeout=70, stream=True)
        if start is not None:
            if response.status_code != 206:
                response.close()
                raise RuntimeError(f"Range request rejected: HTTP {response.status_code}")
            expected = end - start + 1
            cr = response.headers.get("Content-Range", "")
            if not cr.startswith(f"bytes {start}-{end}/"):
                raise RuntimeError(f"Unexpected range: {cr}")
        else:
            response.raise_for_status()
            expected = int(response.headers.get("Content-Length", self.limit + 1))
        if expected + self.total > self.limit:
            response.close()
            raise RuntimeError("Network budget would be exceeded")
        data = bytearray()
        for chunk in response.iter_content(65536):
            self.total += len(chunk)
            data.extend(chunk)
            if self.total > self.limit or len(data) > expected:
                response.close()
                raise RuntimeError("Network budget exceeded")
        record = {"file_id": file_id, "range": headers.get("Range"), "status": response.status_code,
                  "bytes": len(data), "etag": response.headers.get("ETag"),
                  "last_modified": response.headers.get("Last-Modified"),
                  "content_range": response.headers.get("Content-Range")}
        self.requests.append(record)
        response.close()
        if len(data) != expected:
            raise RuntimeError(f"Truncated download {len(data)} != {expected}")
        return bytes(data)

    def size(self, file_id):
        self.fetch(file_id, 0, 0)
        return int(self.requests[-1]["content_range"].rsplit("/", 1)[1])


def zip_members(remote, file_id):
    total = remote.size(file_id)
    tail_start = max(0, total - 65558)
    tail = remote.fetch(file_id, tail_start, total - 1)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("No ZIP EOCD")
    eocd = struct.unpack_from("<4s4H2LH", tail, pos)
    disk, cd_disk, n_disk, n_all, cd_size, cd_offset, comment_len = eocd[1:]
    if disk or cd_disk or n_all != n_disk or cd_size == 0xFFFFFFFF:
        raise RuntimeError("Multipart or ZIP64 archive unsupported")
    directory = remote.fetch(file_id, cd_offset, cd_offset + cd_size - 1)
    entries = []
    offset = 0
    while offset < len(directory):
        fields = struct.unpack_from("<4s6H3L5H2L", directory, offset)
        if fields[0] != b"PK\x01\x02":
            raise RuntimeError("Invalid central directory")
        _, made, extract, flags, method, mt, md, crc, csize, usize, nl, el, cl, ds, ia, ea, local = fields
        rawname = directory[offset + 46:offset + 46 + nl]
        name = rawname.decode("utf-8" if flags & 0x800 else "cp437")
        entries.append({"name": name, "flags": flags, "method": method, "crc32": crc,
                        "compressed_size": csize, "size": usize, "local_header_offset": local})
        offset += 46 + nl + el + cl
    if len(entries) != n_all:
        raise RuntimeError("Central directory count mismatch")
    return entries, {"archive_bytes": total, "members": n_all, "central_directory_offset": cd_offset,
                     "central_directory_bytes": cd_size,
                     "central_directory_sha256": hashlib.sha256(directory).hexdigest(),
                     "whole_archive_downloaded": False, "whole_archive_sha256": None}


def extract_member(remote, file_id, entry):
    offset = entry["local_header_offset"]
    header = remote.fetch(file_id, offset, offset + 29)
    sig, ver, flags, method, mt, md, crc, csize, usize, nl, el = struct.unpack("<4s5H3L2H", header)
    if sig != b"PK\x03\x04" or flags & 1 or method != entry["method"]:
        raise RuntimeError("Unsupported ZIP member header")
    data_start = offset + 30 + nl + el
    packed = remote.fetch(file_id, data_start, data_start + entry["compressed_size"] - 1)
    unpacked = zlib.decompress(packed, -15) if method == 8 else packed if method == 0 else None
    if unpacked is None or len(unpacked) != entry["size"] or (zlib.crc32(unpacked) & 0xFFFFFFFF) != entry["crc32"]:
        raise RuntimeError("ZIP member CRC/size failed")
    return unpacked
