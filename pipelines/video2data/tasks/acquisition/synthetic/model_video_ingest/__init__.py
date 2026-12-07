"""接入登记：把已经存在的文件登记为可回查的数据对象。

输入是 source 清单（路径、SHA-256、来源和配套文件），输出是来源快照与 Asset。
这里不运行 MiniMax，也不把生成 Prompt 当成视频已完成任务的证明。
生成端先完成文件，再通过 generation Manifest 把结果交给本模块。
"""



import shutil


from pathlib import Path


from video2data.common.storage.local import atomic_json, digest, sha256
from video2data.common.utils.timing import timed, span


from video2data.tasks.alignment.camera_pose_estimate import shared as models
from video2data.tasks.annotation.vlm_caption import local_endpoint, parse_annotation
models.local_endpoint = local_endpoint
models.parse_annotation = parse_annotation


@timed('register.copy_and_verify')
def register(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    assets = []
    for row in [source] + source.get("sidecars", []):
        path = Path(row["path"])
        with span('register.input_hash'):
            if sha256(path) != row["sha256"]:
                raise ValueError("input_hash_mismatch")
        role = row.get("role", "video")
        target = folder / ("video.mp4" if role == "video" else role + path.suffix)
        with span('register.copy_file'):
            shutil.copyfile(path, target)
        with span('register.copy_hash'):
            if sha256(target) != row["sha256"]:
                raise ValueError("copy_hash_mismatch")
        assets.append(dict(asset_id="asset_"+row["sha256"], source_uri=path.as_uri(),
            sha256=row["sha256"], size=path.stat().st_size, role=role,
            origin_uri=row.get("origin_uri", row.get("source_url")), readonly=True))
    atomic_json(folder / "source_record.json", source)
    return dict(execution="succeeded", assets=assets, source_record_sha256=digest(source))

