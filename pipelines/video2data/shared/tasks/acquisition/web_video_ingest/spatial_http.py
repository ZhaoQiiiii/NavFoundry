# Retained from the verified 2026-10-16 source adapter; no credentials embedded.
#!/usr/bin/env python3
"""Credential-free downloader. Auth JSON is accepted only on stdin, never persisted.

Input: {"token": "..."} OR {"cookies": [{"name": "...", "value": "...",
"domain": "huggingface.co", "path": "/", "secure": true}]}.
No old token/environment credential is read. Gated terms are never accepted.
"""
import argparse
import csv
import gzip
import hashlib
import http.cookiejar
import io
import json
import os
import re
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

HOST = "https://huggingface.co"
REPO = "FelixYuan-YF/SpatialVID-HQ"
FILE_CAP = 64 * 1024 * 1024
TOTAL_CAP = 200 * 1024 * 1024
META_CAP = 4 * 1024 * 1024
DECOMPRESSED_CAP = 256 * 1024 * 1024


class BudgetExceeded(ValueError):
    pass


class BoundedReader:
    def __init__(self, raw, client=None, cap=256 * 1024 * 1024):
        self.raw, self.client, self.cap, self.count = raw, client, cap, 0

    def read(self, amount=-1):
        available = self.cap - self.count
        if self.client is not None:
            available = min(available, TOTAL_CAP - self.client.total_bytes)
        if available <= 0:
            raise BudgetExceeded("STREAM_BUDGET_EXHAUSTED")
        amount = min(65536 if amount < 0 else amount, available)
        data = self.raw.read(amount)
        self.count += len(data)
        if self.client is not None:
            self.client.total_bytes += len(data)
        return data


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = urllib.parse.urlsplit(newurl).hostname or ""
        if not (host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")):
            raise ValueError("UNAPPROVED_REDIRECT_HOST")
        out = super().redirect_request(req, fp, code, msg, headers, newurl)
        if host != "huggingface.co":
            out.remove_header("Authorization")
            out.remove_header("Cookie")
        return out


class Client:
    def __init__(self, credentials):
        self.total_bytes = 0
        self.headers = {"User-Agent": "micro-uav-tiny-sample-poc/1.0"}
        if credentials.get("token"):
            self.headers["Authorization"] = "Bearer " + credentials["token"]
        jar = http.cookiejar.CookieJar()
        cookies = credentials.get("cookies", [])
        if isinstance(cookies, dict):
            cookies = [{"name": k, "value": v} for k, v in cookies.items()]
        for item in cookies:
            domain = item.get("domain", "huggingface.co")
            if domain.lstrip(".") != "huggingface.co":
                continue
            jar.set_cookie(http.cookiejar.Cookie(
                version=0, name=item["name"], value=item["value"], port=None,
                port_specified=False, domain=domain, domain_specified=domain.startswith("."),
                domain_initial_dot=domain.startswith("."), path=item.get("path", "/"),
                path_specified=True, secure=True, expires=None, discard=True,
                comment=None, comment_url=None, rest={"HttpOnly": None}, rfc2109=False))
        self.opener = urllib.request.build_opener(SafeRedirect(), urllib.request.HTTPCookieProcessor(jar))

    def read(self, path, cap=META_CAP):
        req = urllib.request.Request(HOST + path, headers=self.headers)
        with self.opener.open(req, timeout=40) as r:
            size = int(r.headers.get("Content-Length", "0"))
            if size > cap or self.total_bytes + size > TOTAL_CAP:
                raise ValueError("DECLARED_DOWNLOAD_CAP_EXCEEDED")
            data = bytearray()
            while True:
                chunk = r.read(min(65536, cap + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                self.total_bytes += len(chunk)
                if len(data) > cap or self.total_bytes > TOTAL_CAP:
                    raise ValueError("STREAM_DOWNLOAD_CAP_EXCEEDED")
            return bytes(data), dict(r.headers)

    def json(self, path):
        data, _ = self.read(path)
        return json.loads(data) if data.strip() else {}

    def check_access(self):
        # The Hub auth-check endpoint may return plain "OK", not JSON.
        data, _ = self.read("/api/datasets/" + REPO + "/auth-check")
        if data.strip() in (b"", b"OK", b"ok"):
            return
        result = json.loads(data)
        if not isinstance(result, dict):
            raise ValueError("UNEXPECTED_AUTH_CHECK_RESPONSE")

    def tree(self, path):
        result, seen = [], set()
        while path:
            if path in seen or len(seen) >= 10:
                raise ValueError("TREE_PAGINATION_BOUND_EXCEEDED")
            seen.add(path)
            data, headers = self.read(path)
            result.extend(json.loads(data))
            link = next((v for k, v in headers.items() if k.lower() == "link"), "")
            nxt = re.search(r'<([^>]+)>;\s*rel="?next"?', link)
            path = None
            if nxt:
                parsed = urllib.parse.urlsplit(nxt.group(1))
                if parsed.netloc and parsed.netloc != "huggingface.co":
                    raise ValueError("UNAPPROVED_TREE_PAGINATION_HOST")
                if not parsed.path.startswith("/api/datasets/" + REPO + "/tree/"):
                    raise ValueError("UNAPPROVED_TREE_PAGINATION_PATH")
                path = parsed.path + ("?" + parsed.query if parsed.query else "")
        return result, len(seen)


def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def safe_http_failure(error, stage=None):
    """Classify a bounded error body in memory, without emitting its contents."""
    try:
        body = error.read(8192).decode("utf-8", errors="replace").lower()
    except Exception:
        body = ""
    if "fine-grained token settings" in body or "public gated repositories" in body:
        reason = "TOKEN_PUBLIC_GATED_SCOPE_MISSING"
    elif any(text in body for text in ("awaiting review", "awaiting a review", "pending approval", "pending review", "request is pending")):
        reason = "ACCOUNT_APPROVAL_PENDING"
    elif any(text in body for text in ("not in the authorized list", "not in the authorised list", "not been granted access", "access request was rejected")):
        reason = "ACCOUNT_NOT_AUTHORIZED"
    elif any(text in body for text in ("accept the conditions", "accept the terms", "agree to the terms", "must accept")):
        reason = "REPOSITORY_TERMS_NOT_ACCEPTED"
    elif any(text in body for text in ("invalid token", "token is invalid", "invalid credentials", "expired token")):
        reason = "TOKEN_INVALID_OR_EXPIRED"
    elif any(text in body for text in ("authentication required", "must be authenticated", "missing credentials", "not authenticated")):
        reason = "AUTHENTICATION_REQUIRED"
    elif error.code == 403:
        reason = "FORBIDDEN_REASON_UNCONFIRMED"
    elif error.code == 401:
        reason = "UNAUTHORIZED_REASON_UNCONFIRMED"
    else:
        reason = "HTTP_FAILURE_REASON_UNCONFIRMED"
    header_code = error.headers.get("X-Error-Code") if error.headers else None
    # Header values are not echoed unchecked, either.
    known_codes = {"GatedRepo", "RepoNotFound", "EntryNotFound", "RevisionNotFound", "BadRequest"}
    result = {"status": "blocked" if error.code in (401, 403) else "error",
              "http_status": error.code, "error_code": header_code if header_code in known_codes else None,
              "reason_code": reason}
    if stage:
        result["stage"] = stage
    return result


def role_for(path):
    name = PurePosixPath(path).name.lower()
    if name.endswith((".mp4", ".webm", ".mov")):
        return "video"
    if "caption" in name:
        return "caption"
    if "intrinsic" in name:
        return "intrinsics"
    if "pose" in name:
        return "pose"
    if "index" in name:
        return "indexes"
    if "instruction" in name:
        return "instructions"
    if "mask" in name:
        return "mask"
    return "metadata"


def safe_member_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or "\x00" in name or len(name) > 1024:
        raise ValueError("UNSAFE_ARCHIVE_MEMBER_PATH")
    return path
