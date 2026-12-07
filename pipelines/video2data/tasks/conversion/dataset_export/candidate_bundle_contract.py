"""候选数据包契约：manifest 校验与包内相对读取路径。

候选包只用于检查/预览，不等于正式训练发布。读取入口只接受包内相对路径；
绝对路径、``..``、符号链接和远端 URI 一律拒绝，远端 URI 只能作为来源字符串保存。
"""
import re
from pathlib import Path

import jsonschema

from video2data.common.storage.local import read_json

CANDIDATE_SCHEMA_VERSION = "zerofoundry-candidate-bundle-v1"
CANDIDATE_KIND = "candidate"
CANDIDATE_BUNDLES_DIR = "candidate_bundles"
EXPORTER_VERSION = "candidate-bundle-exporter-v1"
MANIFEST_PATH = "dataset/manifest.json"
PARENT_MANIFEST_PATH = "metadata/manifests/parent/dataset_manifest.json"
DERIVED_MANIFEST_PATH = "metadata/manifests/derived/manifest.json"
STATUS_PATH = "dataset/STATUS.json"
PATH_MAPPING_PATH = "metadata/path-mapping.json"
INDEX_PATHS = {
    "segments": "dataset/indexes/segments.jsonl",
    "wam_windows": "dataset/indexes/wam_windows.jsonl",
    "vla_tasks": "dataset/indexes/vla_tasks.jsonl",
}
SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "candidate_bundle.schema.json"

REMOTE_URI_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
WINDOWS_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")
SCHEMA_CACHE = None


def contract_schema():
    global SCHEMA_CACHE
    if SCHEMA_CACHE is None:
        SCHEMA_CACHE = read_json(SCHEMA_PATH)
    return SCHEMA_CACHE


def relative_parts(relative_path):
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("candidate_path_empty")
    if REMOTE_URI_PATTERN.match(relative_path) or relative_path.lower().startswith("file:"):
        raise ValueError("candidate_path_remote_uri")
    if WINDOWS_ABSOLUTE_PATTERN.match(relative_path):
        raise ValueError("candidate_path_absolute")
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError("candidate_path_absolute")
    if ".." in path.parts:
        raise ValueError("candidate_path_parent_reference")
    if not path.parts:
        raise ValueError("candidate_path_empty")
    return path.parts


def resolve_candidate_file(bundle_root, relative_path):
    """把包内相对路径解析为本地文件路径；任何越界或符号链接都拒绝。"""
    parts = relative_parts(relative_path)
    root = Path(bundle_root)
    if not root.is_dir():
        raise ValueError("candidate_bundle_root_missing")
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("candidate_path_symlink")
    if not current.resolve().is_relative_to(root.resolve()):
        raise ValueError("candidate_path_outside_bundle")
    return current


def validate_candidate_manifest(payload):
    """验证候选包 manifest：身份、父子摘要、索引入口与文件清单自洽。"""
    if not isinstance(payload, dict):
        raise ValueError("candidate_manifest_invalid")
    if payload.get("bundle_kind") == "training_release":
        raise ValueError("candidate_manifest_kind_not_candidate")
    schema_version = payload.get("schema_version")
    if isinstance(schema_version, str) and schema_version.startswith("wam-training-release"):
        raise ValueError("candidate_manifest_schema_not_candidate")
    if payload.get("training_release_created") is True:
        raise ValueError("candidate_manifest_training_release_created")
    if payload.get("training_eligible") is True:
        raise ValueError("candidate_manifest_training_eligible")
    try:
        jsonschema.Draft202012Validator(contract_schema()).validate(payload)
    except jsonschema.ValidationError as error:
        raise ValueError("candidate_manifest_invalid: " + error.message) from None
    seen = set()
    for row in payload["files"]:
        path = row["path"]
        if path == MANIFEST_PATH:
            raise ValueError("candidate_manifest_lists_itself")
        relative_parts(path)
        if path in seen:
            raise ValueError("candidate_manifest_duplicate_file: " + path)
        seen.add(path)
    for name, path in payload["indexes"].items():
        relative_parts(path)
        if path not in seen:
            raise ValueError("candidate_index_not_in_inventory: " + name)
