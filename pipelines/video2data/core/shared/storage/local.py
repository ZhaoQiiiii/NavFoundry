"""本地存储公共工具：内容指纹、原子写入、清单校验和互斥锁。

SHA-256 标识文件内容；digest 标识规范 JSON 的内容，二者不要混用。
原子写入避免半截 JSON 被读取，文件锁避免两个进程同时改同一份状态。
这里只处理本地文件；未知存储协议明确报错，不伪造 TOS 上传成功。
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from video2data.core.shared.utils.timing import timed


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


@timed('storage.sha256')
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@timed('storage.atomic_write_fsync')
def atomic_bytes(path, payload):
    """先写同目录临时文件并刷盘，再原子替换目标路径。
    调用方负责“这个路径能不能改”的版本规则；此工具本身不是不可变存储。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, data):
    atomic_bytes(path, canonical(data) + b"\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def local_path(uri):
    from urllib.parse import urlsplit, unquote
    parsed = urlsplit(str(uri))
    if parsed.scheme not in {"", "file"}:
        raise ValueError("storage_backend_not_implemented: " + parsed.scheme)
    if parsed.scheme and parsed.netloc not in {"", "localhost"}:
        raise ValueError("remote_file_uri_not_supported")
    return Path(unquote(parsed.path) if parsed.scheme else uri).expanduser().resolve()


def safe_child(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError("unsafe_relative_path")
    result = root / p
    if any((root.joinpath(*p.parts[:i])).is_symlink() for i in range(1, len(p.parts) + 1)):
        raise ValueError("symlink_not_allowed")
    if not result.resolve().is_relative_to(root):
        raise ValueError("path_outside_root")
    return result


def inventory(root):
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink_not_allowed")
        if path.is_file():
            rows.append({"path": path.relative_to(root).as_posix(), "size": path.stat().st_size,
                         "sha256": sha256(path)})
    return rows


@timed('storage.check_files')
def check_files(root, files):
    """从磁盘重新检查大小和 SHA-256，发现同名文件被改动也会失败。
    """
    for row in files:
        path = safe_child(root, row["path"])
        if not path.is_file() or path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError("file_integrity_failed: " + row["path"])


@contextmanager
def locked(path):
    """申请非阻塞排他锁；已有进程处理时直接报错，不同时写同一运行。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        os.chmod(path, 0o600)
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("operation_already_running") from e
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
