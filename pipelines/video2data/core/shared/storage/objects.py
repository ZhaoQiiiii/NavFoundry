"""Write-once object stores for delivery prefixes (not wired into the main chain yet).

``file://`` is a real local/NAS backend and the test double for object
semantics. ``tos://`` uses the optional ve-tos SDK; credentials come only from
the process environment and are never stored on the instance's public fields.
尚未接入 register/quality/analysis/vipe/export 主链；保留为后续存储适配基础。
"""
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.parse import urlsplit, unquote

from video2data.core.shared.storage.local import fsync_dir, safe_child, sha256


def split_prefix(uri):
    p = urlsplit(uri)
    if p.query or p.fragment or p.username or p.password or not uri.endswith("/"):
        raise ValueError("invalid_delivery_uri")
    if p.scheme == "file":
        if p.netloc not in {"", "localhost"} or not unquote(p.path).startswith("/"):
            raise ValueError("invalid_delivery_uri")
        return "file", None, unquote(p.path)
    if p.scheme == "tos":
        key = p.path.lstrip("/")
        if not p.hostname or not key or ".." in PurePosixPath(key).parts:
            raise ValueError("invalid_delivery_uri")
        return "tos", p.hostname, key
    raise ValueError("unsupported_delivery_scheme")


def check_key(key):
    """Strict relative key: no empty/``.``/``..`` components, no backslash.

    PurePosixPath would collapse ``data//tmp`` and ``a/./b``; object stores keep
    them verbatim, so components are checked on the raw string instead.
    """
    if not isinstance(key, str) or not key or "\\" in key or "\x00" in key:
        raise ValueError("unsafe_object_key")
    parts = key.split("/")
    if any(part in {"", ".", ".."} for part in parts) or PurePosixPath(key).is_absolute():
        raise ValueError("unsafe_object_key")
    return key


class LocalObjectStore:
    layer = "file"

    def __init__(self, path):
        self.root = Path(path)

    def list(self):
        if not self.root.exists():
            return []
        out = []
        for p in sorted(self.root.rglob("*")):
            if p.is_symlink():
                raise ValueError("symlink_not_allowed")
            if p.is_file():
                out.append(p.relative_to(self.root).as_posix())
        return out

    def head(self, key):
        p = safe_child(self.root, check_key(key))
        return p.stat().st_size if p.is_file() else None

    def put_new(self, key, source):
        """Atomic create; never replaces an existing object."""
        dest = safe_child(self.root, check_key(key))
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".upload-", dir=dest.parent)
        try:
            with os.fdopen(fd, "wb") as out, Path(source).open("rb") as inp:
                shutil.copyfileobj(inp, out, 8 * 1024**2)
                out.flush()
                os.fsync(out.fileno())
            os.link(tmp, dest)  # FileExistsError instead of overwrite
            fsync_dir(dest.parent)
        except FileExistsError as exc:
            raise ValueError("object_exists_refusing_overwrite") from exc
        finally:
            os.unlink(tmp)

    def sha256(self, key):
        return sha256(safe_child(self.root, check_key(key)))

    def get(self, key, dest):
        shutil.copyfile(safe_child(self.root, check_key(key)), dest)


class TosObjectStore:
    """Adapter for ve-tos-python-sdk (``import tos``). Not verified against a
    real bucket in this repository; see implementation_result.md."""
    layer = "tos"

    def __init__(self, bucket, prefix, endpoint, region):
        import tos
        ak = os.environ.get("TOS_ACCESS_KEY") or os.environ.get("VOLC_ACCESSKEY")
        sk = os.environ.get("TOS_SECRET_KEY") or os.environ.get("VOLC_SECRETKEY")
        if not ak or not sk or not endpoint or not region:
            raise ValueError("tos_configuration_missing")
        self._tos = tos
        self._client = tos.TosClientV2(ak, sk, endpoint, region)
        self.bucket, self.prefix = bucket, prefix

    def _key(self, key):
        return self.prefix + check_key(key)

    def list(self):
        keys, token = [], None
        while True:
            r = self._client.list_objects_type2(self.bucket, prefix=self.prefix, continuation_token=token, max_keys=1000)
            keys += [o.key[len(self.prefix):] for o in r.contents]
            if not r.is_truncated:
                return sorted(keys)
            token = r.next_continuation_token

    def head(self, key):
        try:
            return int(self._client.head_object(self.bucket, self._key(key)).content_length)
        except self._tos.exceptions.TosServerError as exc:
            if exc.status_code == 404:
                return None
            raise

    def put_new(self, key, source):
        # HEAD-then-PUT is not atomic against a concurrent writer; the run lock
        # covers this process only. Bucket-side overwrite protection is still
        # an unverified deployment requirement.
        if self.head(key) is not None:
            raise ValueError("object_exists_refusing_overwrite")
        self._client.put_object_from_file(self.bucket, self._key(key), str(source))

    def sha256(self, key):
        import hashlib
        h = hashlib.sha256()
        body = self._client.get_object(self.bucket, self._key(key))
        for block in iter(lambda: body.read(8 * 1024**2), b""):
            h.update(block)
        return h.hexdigest()

    def get(self, key, dest):
        self._client.get_object_to_file(self.bucket, self._key(key), str(dest))


def open_store(uri, tos_endpoint=None, tos_region=None):
    scheme, bucket, path = split_prefix(uri)
    if scheme == "file":
        return LocalObjectStore(path)
    return TosObjectStore(bucket, path, tos_endpoint or os.environ.get("TOS_ENDPOINT"),
                          tos_region or os.environ.get("TOS_REGION"))
