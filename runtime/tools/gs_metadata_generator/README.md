# runtime/tools/gs_metadata_generator — 3DGS 语义元数据 / 标注生成

> 围绕高斯场景做**语义元数据与实例分割标注**的支线工具集。体量最大、依赖较重(视觉大模型),相对独立于采集主链路。

## 定位

给 3DGS 场景打语义标签、生成实例掩码与元数据(gsmetadata)。串联多种视觉模型(YOLO 检测、SAM2 分割、CropFormer、RexOmni 等)+ 一套 shell 编排。

## 内容分组

### 编排入口(shell)
- `gsmetadata_generator.sh` / `gsmetadata_generator3.sh` — 元数据生成主流程(输入 `DATASET_DIR/raw_images/*.jpg`)。
- `masks_generator.sh` — 掩码生成编排。
- `friendly_splat_training.sh` / `friendly_splat_inference.sh` — 高斯相关的训练/推理。

### 检测 / 分割(视觉模型)
- `yolo_collect*.py` + `yolo_collect_run*.sh`、`yolo_sam2.py` + `yolo_sam2_run.sh`、`yolo_test.py` — YOLO 检测及与 SAM2 分割的组合。
- `cropformer_yolo_matching.py` — CropFormer 与 YOLO 结果匹配。
- `rexomni_sam2_run.sh` — RexOmni + SAM2 流程。
- `refine_labels.py` — 标签细化。

### 元数据提取 / 转换 / 查看
- `extract_gsjson.py` / `extract_gsjson2.py` + `extract_gsjson_run.sh` — 从高斯场景提取 gsjson 元数据。
- `convert_splat.py` — 高斯格式转换。
- `traj_generator.py` — 轨迹生成(为渲染取图铺路)。
- `run_server.py` + `view_scene.html` / `view_scene.sh` — 起服务在浏览器查看场景。

## 现状提醒

- 这是**相对独立的标注/元数据支线**,不在"预处理→采集"主流程的关键路径上。
- 依赖较重(多种视觉大模型),文件多而杂;理解主流水线时可暂时略过,需要语义标注时再深入。
