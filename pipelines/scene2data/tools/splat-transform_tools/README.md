# pipelines/scene2data/tools/splat-transform_tools — 点云加工(预处理核心)

> 把压缩的 3DGS 点云加工成可采集/建图的形式,对应 `collect.sh` 的预处理阶段(由 `pipelines/scene2data/runtime/utils/preprocess.sh` 执行)。
> 由 `pipelines/scene2data/runtime/utils/preprocess.sh` 与 `pipelines/scene2data/runtime/utils/splat-transform_tools.sh` 调度。

## 定位

预处理流水线的实现层:解压 → 去噪 → 体素化 → 建图 → mesh 表面采样。跨"宿主机"与"splat-transform 容器 + GPU"两处执行。

解压后的 `3dgs.ply` 永久保留在场景根目录，`output/3dgs.ply` 只是预处理/采集期间的临时软链（`../3dgs.ply`），`clean_tmp` 删除 `output/` 时不会丢失真实文件。场景根已有 `3dgs.ply` 时优先复用它；只有不存在时才从压缩 PLY(`element chunk` + `packed_position`)解压或软链普通 PLY。`3dgs_compressed.ply` 与 `3dgs.ply` 同时存在不算“多个输入”，其余多个 `.ply` 仍直接报错。

## 文件组成

- `decompress.sh` — 解压 `3dgs_compressed.ply` → `3dgs.ply`。**splat-transform 容器 + GPU**,`--user` 运行。
- `gs_denoise.py` — 高斯去噪,三重滤波(scale 尺寸上限 / opacity 不透明度 / SOR 统计离群)。
  需**宿主机 `.venv` 的 numpy/scipy**;不覆盖原文件,单独产出去噪结果;阈值可经环境变量调。
- `voxelize.sh` — 体素化。**splat-transform 容器 + GPU**,`--user` 运行。`preprocess.sh` 默认追加
  `--collision-mesh`，同时生成 `3dgs.collision.glb`；如需关闭，去掉该参数即可。
- `voxel_octree.py` — 由体素八叉树生成 `.occ` 的独立工具。**宿主机纯标准库**(无第三方依赖)。
  仍可手工把 `3dgs.voxel.json/bin` 转成 `3dgs.occ`/`3dgs_inflated.occ` 供历史分析使用；
  正式目标点生成不再读取 `.occ`，也不依赖这两份文件。
- `mesh_to_pcd.py` — 把 `3dgs.collision.glb` 采样成最终导航地图 `output/mesh_surface.pcd`。
  **宿主机 `.venv` 的 numpy/trimesh**;`frame=splat-transform` 应用 `diag(-1,-1,1,1)` 对齐世界帧。
  正式预处理不再生成高斯中心 `3dgs.pcd`；旧的 `ply_to_pcd.py` 已删除，已有文件可直接删除。

`targets_generator` 的唯一地图输入是 `output/3dgs.collision.glb`：启动时复用 `mesh_to_pcd.load_world_mesh`
在内存中以 `0.1 m` 分辨率保守体素化表面，并按 ROG 的球形核（`dx²+dy²+dz² <= 9`，额外一格净空）
膨胀后求安全连通分量，不落盘任何栅格缓存。该方案保证相对参考三角面的安全与连通，
但 collision mesh 可能开放：表面体素化无法区分物体内部与房间内部，不能把未标记体素
解释为已证明的真实物理自由空间。

## 执行位置心智模型

| 阶段 | 脚本 | 跑在哪 |
|---|---|---|
| 解压 | decompress.sh | splat-transform 容器 + GPU |
| 去噪 | gs_denoise.py | 宿主机 .venv(numpy/scipy) |
| 体素化 | voxelize.sh | splat-transform 容器 + GPU |
| 建图 | voxel_octree.py | 宿主机 python3(标准库) |
| 导航地图 | mesh_to_pcd.py | 宿主机 .venv(numpy/trimesh) |

> 正式采集固定读取 `output/mesh_surface.pcd`;`3dgs.pcd` 不再是导航输入。

> 原始点云始终保留,去噪只产新文件不覆盖。`pipelines/scene2data/scripts/collect.sh` 在 `collection.clean_tmp: true` 时会在每个场景采集成功后删除该场景的 `output/`;已完成/已失败场景仍会按场景状态跳过,换参重跑需先删除对应场景目录下的 `states.json`。
