# src/tools/splat-transform_tools — 点云加工(预处理核心)

> 把压缩的 3DGS 点云加工成可采集/建图的形式,对应 `run_preprocess` 的四阶段。
> 由 `src/scripts/preprocess.sh` 与 `src/scripts/splat-transform_tools.sh` 调度。

## 定位

预处理流水线的实现层:解压 → 去噪 → 体素化 → 建图。跨"宿主机"与"splat-transform 容器 + GPU"两处执行。

## 文件组成

- `decompress.sh` — 解压 `3dgs_compressed.ply` → `3dgs.ply`。**splat-transform 容器 + GPU**,`--user` 运行。
- `gs_denoise.py` — 高斯去噪,三重滤波(scale 尺寸上限 / opacity 不透明度 / SOR 统计离群)。
  需**宿主机 `.venv` 的 numpy/scipy**;不覆盖原文件,单独产出去噪结果;阈值可经环境变量调。
- `voxelize.sh` — 体素化。**splat-transform 容器 + GPU**,`--user` 运行。
- `voxel_octree.py` — 由体素八叉树生成占据栅格。**宿主机纯标准库**(无第三方依赖)。
  一次产出**两份** `.occ`(共享 origin/dims/resolution):
  - `3dgs.occ` — 原始占据栅格。
  - `3dgs_inflated.occ` — 预膨胀图(`dilate_occ`,26 邻域迭代 r 次 = 切比雪夫立方体,与 gcopter `voxel_map.dilate` 及旧 navigation 的 scipy 立方体膨胀逐格等价)。
  膨胀半径由 `--inflate-radius` 传入,**唯一来源是 `run_preprocess.sh` 的 `INFLATE_RADIUS`**(默认 0.3)。
  这份预膨胀图被 **gcopter 与 targets_generator 共读**,是"膨胀障碍模型 + 体素栅格相位严格一致"的单一真值源(详见根目录 `CLAUDE.md` → 「src/ros_ws/gcopter」章节)。

## 执行位置心智模型

| 阶段 | 脚本 | 跑在哪 |
|---|---|---|
| 解压 | decompress.sh | splat-transform 容器 + GPU |
| 去噪 | gs_denoise.py | 宿主机 .venv(numpy/scipy) |
| 体素化 | voxelize.sh | splat-transform 容器 + GPU |
| 建图 | voxel_octree.py | 宿主机 python3(标准库) |

> 原始点云始终保留,去噪只产新文件不覆盖。`run_preprocess.sh clean` 用于清中间产物换参重跑。
