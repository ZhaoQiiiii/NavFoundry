#!/usr/bin/env python3

import argparse
import json
import os
import re
import shutil
import struct
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d  # type: ignore
import open3d.visualization.gui as gui  # type: ignore
import open3d.visualization.rendering as rendering  # type: ignore
from plyfile import PlyData, PlyElement
from rtree import index as rtree_index  # type: ignore
from scipy.spatial.transform import Rotation
from tqdm import tqdm

VIS_POINT_CLOUD = True  # 是否可视化聚类点云
VIS_3DBBOX = True  # 是否可视化边界框
VIS_LABELS = True  # 是否可视化边界框标签

DISABLE_PROJECTION_STEP2 = False  # 是否禁用 Step2 的 3D-2D 投影语义匹配
DISABLE_FUSION_STEP3 = False  # 是否禁用 Step3 的早期点云融合
DISABLE_FILTER_STEP4 = False  # 是否禁用 Step4 的点云数量/密度/长宽比过滤
DISABLE_FILTER_STEP5 = False  # 是否禁用 Step5 的语义标签过滤 (保留 unknown 和 excluded 标签)

# Step2
MIN_PROJ_POINTS = 10  # 剔除点数极少的点云簇，加速投影计算
RATIO_THRESHOLD = 0.05  # 2D 投影命中点数比例阈值

# Step3
CLUSTER_FUSION_MARGIN = 0.05  # 早期融合时 AABB 的膨胀边距，用于捕捉相邻碎片

# Step4
MIN_POINTS_SEC = 100  # 实例点云数量下限 (低于此值不生成 BBox)
MAX_ASPECT_RATIO = 15.0  # 几何长宽比上限 (最长边/最短边 > 此值将被剔除，用于过滤针状/片状伪影)
MIN_DENSITY = 10.0  # 点云密度下限 (点数/体积) (用于剔除体积巨大但点数稀少的虚假噪点框)

# Step5
IOU_MERGE_THRESHOLD = 0.05  # 同标签 BBox 的 3D IoU 合并阈值
EXCLUDED_LABELS = {"room", "floor", "wall", "background"}  # 需要直接剔除的特殊场景/背景标签


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    return struct.unpack(endian_character + format_char_sequence, fid.read(num_bytes))


def read_colmap_bin(sparse_dir):
    cameras, images = {}, {}

    sparse_dir = Path(sparse_dir)
    cam_bin_path = sparse_dir / "cameras.bin"
    with open(cam_bin_path, "rb") as f:
        num_cameras = read_next_bytes(f, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_id, _, width, height = read_next_bytes(f, 24, "iiQQ")
            params = read_next_bytes(f, 32, "dddd")
            cameras[camera_id] = {"width": width, "height": height, "params": params}

    img_bin_path = sparse_dir / "images.bin"
    with open(img_bin_path, "rb") as f:
        num_images = read_next_bytes(f, 8, "Q")[0]
        for _ in range(num_images):
            data = read_next_bytes(f, 64, "idddddddi")
            image_id, qvec, tvec, camera_id = data[0], np.array(data[1:5]), np.array(data[5:8]), data[8]
            name_bytes = []
            while True:
                char = f.read(1)
                if char == b"\x00" or not char: break
                name_bytes.append(char)
            name = b"".join(name_bytes).decode("utf-8")
            num_points2D = read_next_bytes(f, 8, "Q")[0]
            f.seek(num_points2D * 24, 1)
            images[image_id] = {"name": name, "qvec": qvec, "tvec": tvec, "camera_id": camera_id}
    return cameras, images


def project_cluster(points_3d, camera, image):
    r_quat = [image["qvec"][1], image["qvec"][2], image["qvec"][3], image["qvec"][0]]
    R = Rotation.from_quat(r_quat).as_matrix()
    pts_cam = (R @ points_3d.T).T + image["tvec"]
    mask_z = pts_cam[:, 2] > 0.1
    if not np.any(mask_z): return np.empty((0, 2))
    pts_cam = pts_cam[mask_z]
    fx, fy, cx, cy = camera["params"]
    u = fx * (pts_cam[:, 0] / pts_cam[:, 2]) + cx
    v = fy * (pts_cam[:, 1] / pts_cam[:, 2]) + cy
    mask_uv = (u >= 0) & (u < camera["width"]) & (v >= 0) & (v < camera["height"])
    if not np.any(mask_uv): return np.empty((0, 2))
    return np.stack([u[mask_uv], v[mask_uv]], axis=-1).astype(int)


def parse_label_from_filename(filename: str):
    # 移除文件后缀
    base_name = filename.replace("_mask.png", "").replace("_mask", "")
    # 移除开头可能包含的 mask_idx (例如 "0_")
    base_name = re.sub(r'^\d+_', '', base_name)
    # 移除末尾可能包含的 det_idx (例如 "_1")
    base_name = re.sub(r'_\d+$', '', base_name)
    # 把下划线恢复为空格，保证标签显示正常 (例如 "office_chair" -> "office chair")
    return base_name.replace('_', ' ')


def check_should_merge(min1, max1, min2, max2):
    """检查两个 3D 轴对齐边界框(AABB)是否应该合并（处理相交、包含以及有间隙的碎片，同时避免错误合并密集小物体）"""
    vol1 = np.prod(np.maximum(0.0, max1 - min1))
    vol2 = np.prod(np.maximum(0.0, max2 - min2))

    # 计算交集 AABB
    inter_min = np.maximum(min1, min2)
    inter_max = np.minimum(max1, max2)
    inter_dims = np.maximum(0.0, inter_max - inter_min)
    inter_vol = np.prod(inter_dims)

    # 包含无条件合并：如果交集体积等于其中一个框的体积（考虑浮点误差），即说明被完全包含
    if inter_vol > 0 and inter_vol >= min(vol1, vol2) - 1e-6:
        return True

    # 将相同标签的合并改成计算 iou
    union_vol = vol1 + vol2 - inter_vol
    iou = inter_vol / max(union_vol, 1e-9)

    # 如果 IoU 达到阈值，则允许合并
    if iou > IOU_MERGE_THRESHOLD:
        return True

    return False


def transform_gaussian_ply(input_ply, output_ply, T):
    """复用原脚本的 3DGS PLY 变换逻辑"""
    plydata = PlyData.read(input_ply)
    v = plydata['vertex']
    s_factor = np.linalg.norm(T[0, :3])
    xyz = np.stack([v['x'], v['y'], v['z']], axis=1)
    xyz_homo = np.hstack([xyz, np.ones((xyz.shape[0], 1))])
    xyz_aligned = (xyz_homo @ T.T)[:, :3]
    q_raw = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=1)
    R_mat = T[:3, :3] / s_factor
    r_src = Rotation.from_quat(q_raw[:, [1, 2, 3, 0]])
    r_target = Rotation.from_matrix(R_mat) * r_src
    q_new = r_target.as_quat()[:, [3, 0, 1, 2]]
    new_vertex = v.data.copy()
    new_vertex['x'], new_vertex['y'], new_vertex['z'] = xyz_aligned.T
    new_vertex['rot_0'], new_vertex['rot_1'], new_vertex['rot_2'], new_vertex['rot_3'] = q_new.T

    if 'scaling_0' in v.data.dtype.names:
        log_scale = np.log(s_factor)
        new_vertex['scaling_0'] += log_scale
        new_vertex['scaling_1'] += log_scale
        new_vertex['scaling_2'] += log_scale
    PlyData([PlyElement.describe(new_vertex, 'vertex')]).write(output_ply)


def step1_align_scene():
    print(f"\n--- Step 1: Aligning Scene ---")
    if os.path.exists(ALIGNED_SPLAT_PLY_FILE) and os.path.exists(ALIGNED_COLOR_PLY_FILE):
        print(f"  Existing aligned files, skipping alignment...\n")
        return None

    if not os.path.exists(COLOR_PLY_FILE):
        print(f"  [Error] {COLOR_PLY_FILE} not found. Align Step cannot proceed.")
        return None

    pcd = o3d.io.read_point_cloud(COLOR_PLY_FILE)

    pcd_for_ransac, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=1.0)
    np.random.seed(42)
    plane_model, inliers = pcd_for_ransac.segment_plane(distance_threshold=0.03, ransac_n=3, num_iterations=1000)

    [a, b, c, _] = plane_model
    n = np.array([a, b, c])
    n /= np.linalg.norm(n)
    if n[2] < 0: n = -n

    z_axis = np.array([0, 0, 1])
    v_cross = np.cross(n, z_axis)
    s = np.linalg.norm(v_cross)
    cos_val = np.dot(n, z_axis)

    if s >= 1e-6:
        vx = np.array([[0, -v_cross[2], v_cross[1]],
                       [v_cross[2], 0, -v_cross[0]],
                       [-v_cross[1], v_cross[0], 0]])
        R_tilt = np.eye(3) + vx + (vx @ vx) * ((1 - cos_val) / (s ** 2))
    else:
        R_tilt = np.eye(3)

    T = np.eye(4)
    T[:3, :3] = R_tilt

    ground_pts = np.asarray(pcd_for_ransac.select_by_index(inliers).points)
    rotated_ground_pts = ground_pts @ R_tilt.T
    z_floor = np.percentile(rotated_ground_pts[:, 2], 5)
    T[2, 3] = -z_floor

    flip = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    T = flip @ T

    for path in [ALIGNED_SPLAT_PLY_FILE, ALIGNED_COLOR_PLY_FILE, ALIGNED_MESH_FILE]:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    if os.path.exists(SPLAT_PLY_FILE):
        transform_gaussian_ply(SPLAT_PLY_FILE, ALIGNED_SPLAT_PLY_FILE, T)

    if os.path.exists(COLOR_PLY_FILE):
        pcd_color = o3d.io.read_point_cloud(COLOR_PLY_FILE)
        pcd_color.transform(T)
        o3d.io.write_point_cloud(ALIGNED_COLOR_PLY_FILE, pcd_color)

    if os.path.exists(MESH_FILE):
        mesh = o3d.io.read_triangle_mesh(MESH_FILE)
        mesh.transform(T)
        o3d.io.write_triangle_mesh(ALIGNED_MESH_FILE, mesh)

    if os.path.exists(LABELS_FILE):
        os.makedirs(os.path.dirname(ALIGNED_LABELS_FILE), exist_ok=True)
        shutil.copy(LABELS_FILE, ALIGNED_LABELS_FILE)

    print("  Scene Alignment & Prep Done!\n\n")
    return T


def step2_semantic_matching(valid_clusters, cluster_points_dict, sparse_dir, sub_masks_dir):
    print(f"--- Step 2: Semantic Matching via 2D-3D Projection ---")

    filtered_clusters = []
    cluster_to_semantic = {}
    print_info = {}

    for cid in valid_clusters:
        if len(cluster_points_dict[cid]) >= MIN_PROJ_POINTS:
            filtered_clusters.append(cid)
        else:
            # 点数太少，直接剔除（不赋予未知标签）
            print_info[int(cid)] = {
                "status": f"❌ REJECT: Pts < {MIN_PROJ_POINTS}",
                "label": "N/A",
                "details": f"Skipped: Pts < {MIN_PROJ_POINTS}"
            }

    print(f"  [Pre-filter] Valid clusters for projection: {len(filtered_clusters)} / {len(valid_clusters)} (pts >= {MIN_PROJ_POINTS})")

    # 如果过滤后有满足条件的簇，才进行投影计算
    if filtered_clusters:
        cameras, images = read_colmap_bin(sparse_dir)

        global_hits_pool = {int(cid): {} for cid in filtered_clusters}
        cluster_total_projections = {int(cid): 0 for cid in filtered_clusters}

        img_list = list(images.values())

        for img_info in tqdm(img_list, desc="  Projecting Frames"):
            cam = cameras[img_info["camera_id"]]
            frame_dir_name = Path(img_info["name"]).stem
            frame_mask_path = sub_masks_dir / frame_dir_name

            if not frame_mask_path.exists():
                continue

            current_frame_masks = []
            for mask_file in frame_mask_path.glob("*_mask.png"):
                mask_img = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                if mask_img is None: continue
                label = parse_label_from_filename(mask_file.name)
                current_frame_masks.append((label, mask_img))

            if not current_frame_masks:
                continue

            # 仅对过滤后的有效簇进行投影
            for cid in filtered_clusters:
                pts = cluster_points_dict[cid]
                pixels = project_cluster(pts, cam, img_info)

                if pixels.shape[0] == 0:
                    continue

                cluster_total_projections[int(cid)] += pixels.shape[0]

                for label, mask_img in current_frame_masks:
                    hits = np.count_nonzero(mask_img[pixels[:, 1], pixels[:, 0]])
                    if hits > 0:
                        global_hits_pool[int(cid)][label] = global_hits_pool[int(cid)].get(label, 0) + hits

        # 结算投影结果
        for cid in filtered_clusters:
            hits_dict = global_hits_pool[int(cid)]
            total_proj = cluster_total_projections[int(cid)]

            if not hits_dict or total_proj == 0:
                print_info[int(cid)] = {
                    "status": "❌ REJECT: No projection hits",
                    "label": "N/A",
                    "details": "0.0%"
                }
                continue

            best_label = max(hits_dict, key=hits_dict.get)
            max_hits = hits_dict[best_label]
            ratio = max_hits / total_proj

            if ratio > RATIO_THRESHOLD:
                # 只有真正匹配成功的，才保存进语义匹配结果里
                cluster_to_semantic[int(cid)] = {"label": best_label, "details": f"{ratio:.1%} ({best_label})"}
                print_info[int(cid)] = {
                    "status": "✅ PASS  ",
                    "label": best_label,
                    "details": f"{ratio:.1%} ({best_label})"
                }
            else:
                # 比例过低被拒绝的，不分配任何标签
                print_info[int(cid)] = {
                    "status": f"❌ REJECT: Ratio < {RATIO_THRESHOLD}",
                    "label": "N/A",
                    "details": f"Failed: {ratio:.1%} ({best_label})"
                }

    print(f"{'-' * 90}")
    # 统一打印所有簇（包含被预过滤掉的簇）的结果
    for cid in valid_clusters:
        pts_count = len(cluster_points_dict[cid])
        info = print_info.get(int(cid), {})

        status_tag = info.get("status", "❌ REJECT: Unknown error")
        label_text = info.get("label", "N/A")
        details = info.get("details", "")

        print(f"  ID: {cid:<5} | {status_tag:<40} | Label: {label_text:<20} | Pts: {pts_count:<8} | Info: {details}")

    print("  \nSemantic Matching Completed!\n\n")
    return cluster_to_semantic


def step3_gauss_cluster_fusion(xyz, instance_labels, matching_data):
    print(f"--- Step 3: Gauss Cluster Fusion ---")

    if DISABLE_FUSION_STEP3:
        print("  [Warning] Step 3 fusion is disabled. Keeping original labels.")
        return instance_labels

    unique_labels = np.unique(instance_labels)

    cluster_boxes = {}

    # 1. 提取有效簇的 AABB，剔除绝对死簇
    for cid in unique_labels:
        if cid == -1:
            continue
        pts = xyz[instance_labels == cid]
        # 极少点数大概率是空中孤立噪点，直接剔除（在后续操作中自然变成 -1）
        if len(pts) < 10:
            continue

        # 计算 AABB 并略微膨胀，以捕捉空间中紧密相邻的碎片
        min_pt = np.min(pts, axis=0) - CLUSTER_FUSION_MARGIN
        max_pt = np.max(pts, axis=0) + CLUSTER_FUSION_MARGIN
        cluster_boxes[cid] = (min_pt, max_pt)

    # 2. 按 Step2 的语义标签对簇进行严格分组 (剔除未分配标签的碎片)
    label_groups = defaultdict(list)
    for cid in cluster_boxes.keys():
        if DISABLE_PROJECTION_STEP2:
            # 如果禁用了投影匹配，则默认退化为基于距离的盲合并
            label_groups["all_clusters"].append(cid)
        else:
            # 获取前序传入的语义标签
            info = matching_data.get(int(cid))
            if info and isinstance(info, dict):
                label = info.get("label")
                if label:
                    # 只有具有明确语义标签的簇，才被分到对应的标签组中准备合并
                    label_groups[label].append(cid)

    # 初始化并查集
    parent = {cid: cid for cid in cluster_boxes.keys()}

    def find(i):
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # 3. 仅在同类标签组内部进行 AABB 相交测试
    # --- 优化点 5：使用 R-Tree (空间索引树) 进行工程优化 ---
    for label, cids in label_groups.items():
        # 创建 R-Tree 索引实例
        p = rtree_index.Property()
        p.dimension = 3  # <--- 新增这行，显式声明这是一个 3D 空间索引树
        idx = rtree_index.Index(properties=p)

        # 将该标签组的所有簇的 AABB 插入 R-Tree
        for i, cid in enumerate(cids):
            min_pt, max_pt = cluster_boxes[cid]
            # rtree 包裹格式: (xmin, ymin, zmin, xmax, ymax, zmax)
            idx.insert(i, (min_pt[0], min_pt[1], min_pt[2], max_pt[0], max_pt[1], max_pt[2]))

        # 遍历查找相交
        for i, cid1 in enumerate(cids):
            min1, max1 = cluster_boxes[cid1]
            # 从 R-Tree 中快速检索与当前 AABB 相交的所有包围盒索引
            intersecting_indices = list(idx.intersection((min1[0], min1[1], min1[2], max1[0], max1[1], max1[2])))
            for j in intersecting_indices:
                # 避免自我相交以及重复合并
                if i < j:
                    cid2 = cids[j]
                    union(cid1, cid2)

    # ---------------------------------------------------

    # 4. 将合并后的新 ID 写入一个新的标签数组
    new_instance_labels = np.full_like(instance_labels, -1)
    merged_count = 0
    for cid in cluster_boxes.keys():
        root_cid = find(cid)
        mask = (instance_labels == cid)
        new_instance_labels[mask] = root_cid
        if cid != root_cid:
            merged_count += 1

    print(f"  Processed {len(cluster_boxes)} valid sub-clusters. Merged {merged_count} fragments.\n\n")
    return new_instance_labels


def step4_geometric_filtering(xyz, instance_labels, matching_data):
    print(f"--- Step 4: Geometric Filtering ---")
    unique_labels, counts = np.unique(instance_labels, return_counts=True)

    valid_clusters = []
    cluster_points_dict = {}

    print(f"{'-' * 90}")

    # 如果用户启用了禁用过滤开关，则保留所有的 cluster
    if DISABLE_FILTER_STEP4:
        print("  [Warning] Step 4 filtering is disabled. Keeping all clusters.")
        for cid in unique_labels:
            if cid == -1:
                continue

            # 【核心修改】即使禁用了过滤，也不应该保留在 Step 2 已经被淘汰的簇
            if int(cid) not in matching_data:
                continue

            valid_clusters.append(cid)
            cluster_points_dict[cid] = xyz[instance_labels == cid]
        print(f"\n  Total clusters kept: {len(valid_clusters)}\n")
        return valid_clusters, cluster_points_dict

    for cid, count in zip(unique_labels, counts):
        if cid == -1:
            continue

        # 【核心修改】如果当前簇在 matching_data 中没有数据，说明它在 Step 2
        # 已经被判定为无效并剔除了。直接跳过，不在本步骤再次打印它的 REJECT 信息！
        if int(cid) not in matching_data:
            continue

        match_info = matching_data.get(int(cid))
        if isinstance(match_info, dict):
            label_text = match_info.get("label", "N/A")
        else:
            label_text = match_info if match_info else "N/A"

        if count < MIN_POINTS_SEC:
            status_tag = f"❌ REJECT: Pts < {MIN_POINTS_SEC}"
            print(f"  ID: {cid:<5} | {status_tag:<40} | Label: {label_text:<20} | Pts: {count:<8}")
            continue

        pts = xyz[instance_labels == cid]

        # --- 优化点 2：取消 step4 中统计滤波操作，只在 step5 中执行该操作 ---
        # 移除了原有的 remove_statistical_outlier 计算
        filtered_pts = pts

        # 点云点数过滤
        if len(filtered_pts) < 5:
            filtered_pts = pts

        # 长宽比过滤
        min_pt, max_pt = np.min(filtered_pts, axis=0), np.max(filtered_pts, axis=0)
        dimensions = max_pt - min_pt
        max_dim = np.max(dimensions)
        min_dim = np.min(dimensions)
        if max_dim / (min_dim + 1e-6) > MAX_ASPECT_RATIO:
            status_tag = f"❌ REJECT: Extreme aspect ratio"
            print(f"  ID: {cid:<5} | {status_tag:<40} | Label: {label_text:<20} | Pts: {count:<8}")
            continue

        # 点云密度过滤
        volume = dimensions[0] * dimensions[1] * dimensions[2]
        density = count / max(volume, 1e-6)

        if density >= MIN_DENSITY:
            valid_clusters.append(cid)
            cluster_points_dict[cid] = pts
            status_tag = "✅ PASS  "
            print(f"  ID: {cid:<5} | {status_tag:<40} | Label: {label_text:<20} | Pts: {count:<8} | Den: {density:.1f}")
        else:
            status_tag = f"❌ REJECT: Density < {MIN_DENSITY}"
            print(f"  ID: {cid:<5} | {status_tag:<40} | Label: {label_text:<20} | Pts: {count:<8} | Den: {density:.1f} (Vol: {volume:.1f})")

    print(f"\n  Valid clusters passed filter: {len(valid_clusters)}\n")
    return valid_clusters, cluster_points_dict


def step5_generate_3d_bboxes(matching_data, valid_clusters):
    print(f"--- Step 5: 3D BBox Generation ---")

    if not os.path.exists(ALIGNED_COLOR_PLY_FILE) or not os.path.exists(ALIGNED_LABELS_FILE):
        print(f"  [Error] Aligned files not found.")
        return

    pcd = o3d.io.read_point_cloud(ALIGNED_COLOR_PLY_FILE)

    # 动态载入标签
    labels = np.load(ALIGNED_LABELS_FILE)

    all_points = np.asarray(pcd.points)
    max_id = int(np.max(labels))

    colors = np.asarray(pcd.colors).copy()
    color_threshold = 0.05
    gray_color = np.array([0.1, 0.1, 0.1])

    # 染灰极暗的点(背景)
    bg_indices = np.where(np.all(colors < color_threshold, axis=1))[0]
    colors[bg_indices] = gray_color

    # 将所有未分类（标签为 -1）的点强制染灰，避免保留原色干扰视觉
    unlabeled_mask = (labels == -1)
    if np.any(unlabeled_mask):
        colors[unlabeled_mask] = gray_color

    pcd.colors = o3d.utility.Vector3dVector(colors)

    raw_boxes = []

    print(f"{'-' * 90}")

    for obj_id in range(0, max_id + 1):
        obj_mask = (labels == obj_id)
        if not np.any(obj_mask):
            continue
        obj_points = all_points[obj_mask]
        num_pts = len(obj_points)

        # 【核心修改】如果在 Step4 及之前就已经被判定无效并剔除
        # 直接静默染灰并跳过，不再重复打印剔除信息，保持日志清爽
        if int(obj_id) not in valid_clusters:
            if num_pts > 0:
                obj_indices_full = np.where(labels == obj_id)[0]
                colors[obj_indices_full] = gray_color
            continue

        match_info = matching_data.get(int(obj_id))
        if isinstance(match_info, dict):
            obj_label_text = match_info.get("label")
        else:
            obj_label_text = match_info

        # 如果在此步连标签都没有，说明是在 Step 2 中就已经被剔除的簇
        if obj_label_text is None:
            if not DISABLE_FILTER_STEP5:
                if num_pts > 0:
                    obj_indices_full = np.where(labels == obj_id)[0]
                    colors[obj_indices_full] = gray_color
                continue
            else:
                obj_label_text = f"cluster_{obj_id}"

        is_rejected = False
        status_tag = "✅ PASS  "

        # 此时只需专注于 Step 5 专属的过滤：剔除特殊/背景标签 (Excluded label)
        if not DISABLE_FILTER_STEP5:
            if any(ex_label in obj_label_text.lower() for ex_label in EXCLUDED_LABELS):
                status_tag = f"❌ REJECT: Excluded label"
                is_rejected = True

        if is_rejected:
            if num_pts > 0:
                obj_indices_full = np.where(labels == obj_id)[0]
                colors[obj_indices_full] = gray_color

            print(f"  ID: {obj_id:<5} | {status_tag:<40} | Label: {obj_label_text:<20} | Pts: {num_pts:<20}")
            continue

        # 离群点过滤 (由先前的多次合并变为仅在 Step5 的最终出口处执行一次)
        temp_pcd_obj = o3d.geometry.PointCloud()
        temp_pcd_obj.points = o3d.utility.Vector3dVector(obj_points)

        ideal_nb = max(50, min(200, int(num_pts / 10)))
        nb_neighbors = max(3, min(ideal_nb, num_pts - 1))
        cl, ind = temp_pcd_obj.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=1.2)

        # 将被过滤掉的离群点颜色染灰，避免影响可视化
        ind = list(ind)
        filtered_obj_points = np.asarray(temp_pcd_obj.select_by_index(ind).points)
        num_filtered_pts = len(filtered_obj_points)

        if num_filtered_pts == 0:
            obj_indices_full = np.where(labels == obj_id)[0]
            colors[obj_indices_full] = gray_color
            continue

        outlier_mask = np.ones(len(obj_points), dtype=bool)
        outlier_mask[ind] = False
        outlier_indices_in_full = np.where(labels == obj_id)[0][outlier_mask]
        if len(outlier_indices_in_full) > 0:
            colors[outlier_indices_in_full] = gray_color

        obj_min_pt = np.min(filtered_obj_points, axis=0)
        obj_max_pt = np.max(filtered_obj_points, axis=0)

        print(f"  ID: {obj_id:<5} | {status_tag:<40} | Label: {obj_label_text:<20} | Pts: {f'{num_pts} -> {num_filtered_pts}':<20}")

        raw_boxes.append({
            "id": str(int(obj_id)),
            "label": obj_label_text,
            "min_pt": obj_min_pt,
            "max_pt": obj_max_pt
        })

    # --- 对存在合并条件的同类标签 3D BBox 进行合并 ---
    print(f"\n--- Applying 3D BBox Smart Merge (IoU > {IOU_MERGE_THRESHOLD} & Containment) ---")
    merged_boxes = []
    boxes_by_label = defaultdict(list)

    for b in raw_boxes:
        boxes_by_label[b['label']].append(b)

    for label, boxes in boxes_by_label.items():
        # 使用 while 循环解决"链式相交"问题(例如A连B，B连C，使得ABC合并为一个)
        while True:
            merged_for_label = []
            merged_this_round = False
            for box in boxes:
                merged_into_existing = False
                for m_box in merged_for_label:
                    if check_should_merge(box['min_pt'], box['max_pt'], m_box['min_pt'], m_box['max_pt']):
                        # 合并逻辑：取最小边界和最大边界的极值
                        m_box['min_pt'] = np.minimum(m_box['min_pt'], box['min_pt'])
                        m_box['max_pt'] = np.maximum(m_box['max_pt'], box['max_pt'])
                        m_box['id'] += f"_{box['id']}"  # 追踪合并前的原始 ID
                        merged_into_existing = True
                        merged_this_round = True
                        print(f"  [Merge] Merged ID {box['id']} into {m_box['id']} (Label: {label})")
                        break
                if not merged_into_existing:
                    merged_for_label.append(box)
            boxes = merged_for_label
            if not merged_this_round:
                break
        merged_boxes.extend(merged_for_label)

    # 为合并到一个 BBox 内的点云碎片分配统一的新颜色
    np.random.seed(42)  # 固定随机种子，确保多次运行同一套数据生成的颜色一致

    # 生成最终的 BBox 列表用于 JSON 保存和 Open3D 可视化
    bboxes_list = []
    viz_bboxes = []
    new_ins_id = 1

    for m_box in merged_boxes:
        # 生成一个随机颜色用于这个合并后的实例
        inst_color = np.random.uniform(0.2, 0.9, 3)

        # 提取当前 BBox 包含了哪些原始物体的 ID
        orig_ids = m_box['id'].split('_')
        valid_indices_list = []

        for orig_id_str in orig_ids:
            orig_id = int(orig_id_str)
            # 找到对应原始 ID 的所有点
            obj_indices = np.where(labels == orig_id)[0]

            # 为了不覆盖已经染成深灰色的背景点或离群点
            # 我们通过判断颜色是否与 gray_color (0.1, 0.1, 0.1) 存在差异来进行过滤
            is_not_gray = np.any(np.abs(colors[obj_indices] - gray_color) > 1e-3, axis=1)
            valid_indices = obj_indices[is_not_gray]
            valid_indices_list.append(valid_indices)

            # 将同属一个实例的有效点云染成同一个颜色
            colors[valid_indices] = inst_color

        # 提取当前实例的所有有效点索引
        all_valid_indices = np.concatenate(valid_indices_list) if len(valid_indices_list) > 0 else np.array([])

        if len(all_valid_indices) < 4:  # 点数过少无法计算 OBB
            continue

        inst_points = all_points[all_valid_indices]

        # --- 优化点 3 修复版：直接利用 cv2.minAreaRect 提供的方向和尺寸构建 OBB ---
        # 1. 提取所有点的 XY 坐标，投影到 2D 地平面上计算最小外接矩形
        xy_points = inst_points[:, :2].astype(np.float32)
        # rect 返回: ((center_x, center_y), (width, height), angle)
        rect = cv2.minAreaRect(xy_points)

        # 2. 提取 2D 矩形的中心、尺寸和旋转角度
        (center_x, center_y), (rect_w, rect_h), angle_deg = rect

        # 3. 将角度转换为弧度，并计算 2D 旋转矩阵的基底
        angle_rad = np.deg2rad(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        # OpenCV 的角度是顺时针的，所以旋转基底如下：
        d1 = np.array([cos_a, sin_a])  # 对应 width 的方向
        d2 = np.array([-sin_a, cos_a])  # 对应 height 的方向

        # 4. 获取独立的 Z 轴高度边界（保证垂直边绝对平行于世界 Z 轴）
        z_min = np.min(inst_points[:, 2])
        z_max = np.max(inst_points[:, 2])
        extent3 = max(z_max - z_min, 1e-6)
        center_z = (z_min + z_max) / 2.0

        # 5. 组装最终的 3D OBB 参数
        center = np.array([center_x, center_y, center_z])
        # 这里的 extent 顺序必须与 R_mat 的列顺序严格对应！
        extent = np.array([max(rect_w, 1e-6), max(rect_h, 1e-6), extent3])

        # 构造旋转矩阵：前两列是 2D 基底，第三列是 [0, 0, 1] 锁死 Z 轴
        R_mat = np.array([
            [d1[0], d2[0], 0.0],
            [d1[1], d2[1], 0.0],
            [0.0, 0.0, 1.0]
        ])

        obb = o3d.geometry.OrientedBoundingBox(center, R_mat, extent)
        obb.color = (1, 0, 0)
        # -------------------------------------------------------------------

        # 获取 OBB 的 8 个顶点用于 JSON 输出
        obb_vertices = np.asarray(obb.get_box_points())

        vertices_json = [
            {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])} for v in obb_vertices
        ]

        bboxes_list.append({
            "ins_id": str(new_ins_id),
            "label": m_box['label'],
            "bounding_box": vertices_json
        })

        new_ins_id += 1
        # 将 OBB 加入可视化列表
        viz_bboxes.append((obb, m_box['label']))

    # 保存 Labels JSON
    os.makedirs(os.path.dirname(LABELS_JSON), exist_ok=True)
    with open(LABELS_JSON, 'w') as f:
        json.dump(bboxes_list, f, indent=4)
    print(f"\n[Success] Labels JSON saved to: {LABELS_JSON}\n\n")

    # 可视化 3D 点云与 BBox
    if VIS_POINT_CLOUD:
        print("--- Starting Visualization ---")
        app = gui.Application.instance
        app.initialize()

        win = app.create_window("Semantic 3D BBoxes", 1280, 720)
        widget = gui.SceneWidget()
        widget.scene = rendering.Open3DScene(win.renderer)
        widget.scene.set_background([0, 0, 0, 1])
        win.add_child(widget)

        pcd.colors = o3d.utility.Vector3dVector(colors)
        pcd_mat = rendering.MaterialRecord()
        pcd_mat.shader = "defaultUnlit"
        pcd_mat.point_size = 1.5

        widget.scene.add_geometry("scene_pcd", pcd, pcd_mat)

        if VIS_3DBBOX and len(viz_bboxes) > 0:
            line_mat = rendering.MaterialRecord()
            line_mat.shader = "unlitLine"
            line_mat.line_width = 2.0

            # 现在的 bounding_box 是 OBB 对象
            for i, (obb, label_text) in enumerate(viz_bboxes):
                bbox_name = f"bbox_{i}"
                widget.scene.add_geometry(bbox_name, obb, line_mat)

                if VIS_LABELS:
                    center_pos = obb.get_center()
                    lbl = widget.add_3d_label(center_pos, label_text)
                    lbl.color = gui.Color(0.0, 1.0, 0.0, 1.0)

        widget.setup_camera(60, widget.scene.bounding_box, [0, 0, 0])
        print("--- Close the window to continue ---")
        app.run()
        print()


def main():
    # 1. 场景对齐
    step1_align_scene()

    plydata = PlyData.read(SPLAT_PLY_FILE)
    xyz = np.stack([plydata.elements[0][axis] for axis in ["x", "y", "z"]], axis=1)
    original_labels = np.load(LABELS_FILE)

    unique_labels = np.unique(original_labels)
    raw_clusters = [cid for cid in unique_labels if cid != -1]
    raw_cluster_points_dict = {cid: xyz[original_labels == cid] for cid in raw_clusters}

    # 2. 语义投影匹配 (Semantic Projection Matching)
    if DISABLE_PROJECTION_STEP2:
        print("\n--- Skipping 3D-2D Projection ---")
        print("  Generating generic labels for clusters...")
        matching_data = {int(cid): {"label": f"cluster_{cid}"} for cid in raw_clusters}
    else:
        matching_data = step2_semantic_matching(
            valid_clusters=raw_clusters,
            cluster_points_dict=raw_cluster_points_dict,
            sparse_dir=SPARSE_DIR,
            sub_masks_dir=SUB_MASKS_DIR,
        )

    # 3. 高斯点云融合 (Gauss Cluster Fusion)
    instance_labels = step3_gauss_cluster_fusion(xyz, original_labels, matching_data)
    os.makedirs(os.path.dirname(ALIGNED_LABELS_FILE), exist_ok=True)
    np.save(ALIGNED_LABELS_FILE, instance_labels)

    # 4. 几何形态过滤 (Geometric Filtering)
    valid_clusters, cluster_points_dict = step4_geometric_filtering(xyz, instance_labels, matching_data)
    final_matching_data = {}
    for cid in valid_clusters:
        if cid in matching_data:
            final_matching_data[cid] = matching_data[cid]

    # 5. 生成 3D BBox (3D BBox Generation)
    step5_generate_3d_bboxes(final_matching_data, valid_clusters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--colmap_dir", type=Path, required=True, help="Path to colmap directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="Path to output directory")
    parser.add_argument("--use_knn", action="store_true", help="Use KNN clustered PLY and labels")
    args = parser.parse_args()

    COLMAP_DIR = args.colmap_dir.resolve()
    OUTPUT_DIR = args.output_dir.resolve()
    ALIGNED_OUTPUT_DIR = COLMAP_DIR.parent / "aligned_output"

    # 默认输入路径
    SPARSE_DIR = str(COLMAP_DIR / "sparse" / "0")
    SUB_MASKS_DIR = COLMAP_DIR / "sam" / "sub"
    SPLAT_PLY_FILE = str(OUTPUT_DIR / "ply" / "splats_step030000.ply")
    MESH_FILE = str(OUTPUT_DIR / "mesh" / "tsdf_mesh.ply")

    if args.use_knn:
        COLOR_PLY_FILE = str(OUTPUT_DIR / "cluster_result" / "color_cluster_knn.ply")
        LABELS_FILE = str(OUTPUT_DIR / "cluster_result" / "instance_labels_knn.npy")
    else:
        COLOR_PLY_FILE = str(OUTPUT_DIR / "cluster_result" / "color_cluster.ply")
        LABELS_FILE = str(OUTPUT_DIR / "cluster_result" / "instance_labels.npy")

    # 默认输出路径
    ALIGNED_SPLAT_PLY_FILE = str(ALIGNED_OUTPUT_DIR / "ply" / "aligned_splats_step030000.ply")
    ALIGNED_MESH_FILE = str(ALIGNED_OUTPUT_DIR / "mesh" / "aligned_tsdf_mesh.ply")
    LABELS_JSON = str(OUTPUT_DIR / "labels.json")
    MATCHING_RES_FILE = str(OUTPUT_DIR / "matching_res.pt")

    if args.use_knn:
        ALIGNED_COLOR_PLY_FILE = str(ALIGNED_OUTPUT_DIR / "cluster_result" / "aligned_color_cluster_knn.ply")
        ALIGNED_LABELS_FILE = str(ALIGNED_OUTPUT_DIR / "cluster_result" / "aligned_instance_labels_knn.npy")
    else:
        ALIGNED_COLOR_PLY_FILE = str(ALIGNED_OUTPUT_DIR / "cluster_result" / "aligned_color_cluster.ply")
        ALIGNED_LABELS_FILE = str(ALIGNED_OUTPUT_DIR / "cluster_result" / "aligned_instance_labels.npy")

    main()
