#!/usr/bin/env python3

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d  # type: ignore
import open3d.visualization.gui as gui  # type: ignore
import open3d.visualization.rendering as rendering  # type: ignore
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as Rot

MIN_POINTS_SEC = 50  # 实例点云数量下限 (低于此值不生成 BBox)
MAX_ASPECT_RATIO = 15.0  # 几何长宽比上限 (最长边/最短边 > 此值将被剔除，用于过滤针状/片状伪影)
MIN_DENSITY = 500.0  # 点云密度下限 (点数/体积) (用于剔除体积巨大但点数稀少的虚假噪点框)

SAVE_PT = False  # 是否保存特征文件
VIS_3DBBOX = False  # 是否可视化边界框
VIS_LABELS = False  # 是否可视化边界框标签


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
    r_src = Rot.from_quat(q_raw[:, [1, 2, 3, 0]])
    r_target = Rot.from_matrix(R_mat) * r_src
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
    """Step 1: 场景地面RANSAC对齐逻辑"""
    print(f"\n--- Step 1: Aligning Scene (Ensuring consistent coords) ---")
    if os.path.exists(ALIGNED_SPLAT_PLY_FILE) and os.path.exists(ALIGNED_COLOR_PLY_FILE):
        print(f"  Existing aligned files found, skipping alignment...\n")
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

    print("  Scene Alignment & Prep Done!\n")
    return T


def step2_filter_clusters(xyz, instance_labels):
    """Step 2: 根据点数和密度在原始坐标系下过滤点云簇"""
    print(f"\n--- Step 2: Filtering Clusters (Points & Density) ---")
    unique_labels, counts = np.unique(instance_labels, return_counts=True)

    valid_clusters = []
    cluster_points_dict = {}

    print(f"{'-' * 90}")

    for cid, count in zip(unique_labels, counts):
        if cid == -1:
            continue

        if count < MIN_POINTS_SEC:
            status_tag = f"❌ REJECT: Pts < {MIN_POINTS_SEC}"
            print(f"  ID: {cid:<5} | {status_tag:<40} | Pts: {count:<8}")
            continue

        pts = xyz[instance_labels == cid]

        pcd_temp = o3d.geometry.PointCloud()
        pcd_temp.points = o3d.utility.Vector3dVector(pts)
        cl, ind = pcd_temp.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)
        filtered_pts = np.asarray(pcd_temp.select_by_index(ind).points)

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
            print(f"  ID: {cid:<5} | {status_tag:<40} | Pts: {count:<8}")
            continue

        # 点云密度过滤
        volume = dimensions[0] * dimensions[1] * dimensions[2]
        density = count / max(volume, 1e-6)

        if density >= MIN_DENSITY:
            valid_clusters.append(cid)
            cluster_points_dict[cid] = pts
            status_tag = "✅ PASS  "
            print(f"  ID: {cid:<5} | {status_tag:<40} | Pts: {count:<8} | Den: {density:.1f}")
        else:
            status_tag = f"❌ REJECT: Density < {MIN_DENSITY}"
            print(f"  ID: {cid:<5} | {status_tag:<40} | Pts: {count:<8} | Den: {density:.1f} (Vol: {volume:.1f})")

    print(f"\n  Valid clusters passed filter: {len(valid_clusters)}\n")
    return valid_clusters, cluster_points_dict


def step3_generate_and_visualize_bboxes(valid_clusters):
    """Step 3: 基于过滤结果生成对齐后的 3D BBox"""
    print(f"--- Step 3: Generating BBoxes based on Filtered Clusters ---")

    if not os.path.exists(ALIGNED_COLOR_PLY_FILE) or not os.path.exists(ALIGNED_LABELS_FILE):
        print(f"  [Error] Aligned files not found.")
        return

    pcd = o3d.io.read_point_cloud(ALIGNED_COLOR_PLY_FILE)
    labels = np.load(ALIGNED_LABELS_FILE)

    all_points = np.asarray(pcd.points)
    max_id = int(np.max(labels))

    colors = np.asarray(pcd.colors).copy()
    color_threshold = 0.05
    bg_indices = np.where(np.all(colors < color_threshold, axis=1))[0]
    gray_color = np.array([0.1, 0.1, 0.1])
    colors[bg_indices] = gray_color
    pcd.colors = o3d.utility.Vector3dVector(colors)

    bboxes_list = []
    viz_bboxes = []

    print(f"{'-' * 80}")

    for obj_id in range(0, max_id + 1):
        obj_mask = (labels == obj_id)
        obj_points = all_points[obj_mask]
        num_pts = len(obj_points)

        is_rejected = False
        status_tag = "✅ PASS  "

        # 检查逻辑：是否在有效过滤的簇中
        if obj_id not in valid_clusters:
            status_tag = "❌ REJECT: Filtered out by density/count"
            is_rejected = True

        if is_rejected:
            if num_pts > 0:
                obj_indices_full = np.where(labels == obj_id)[0]
                colors[obj_indices_full] = gray_color
            continue

        # 因为没有语义匹配了，这里给一个默认标签
        obj_label_text = f"instance_{int(obj_id)}"
        details = ""

        # 离群点过滤
        temp_pcd_obj = o3d.geometry.PointCloud()
        temp_pcd_obj.points = o3d.utility.Vector3dVector(obj_points)

        # 统计滤波
        # nb_neighbors: 算法在计算某个点的局部密度时，会寻找其周围最近的 nb_neighbors 个邻居点，值越大考察的局部范围越广
        # std_ratio: 如果一个点到其邻居的平均距离大于 "均值 + std_ratio * 标准差"，该点就会被判定为离群点剔除，值越小过滤越严格
        # cl, ind = temp_pcd_obj.remove_statistical_outlier(nb_neighbors=int(MIN_POINTS_SEC / 2.0), std_ratio=2.5)
        cl, ind = temp_pcd_obj.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)

        # DBSCAN (保留最大连通域，提取物体的点云主体)
        # eps: 邻域搜索半径，如果两点间距离小于 eps，则视为属于同一个连通域
        # min_points: 形成一个有效连通域所需的最小点数，在 eps 半径范围内至少要找到 min_points 个点，才能算作一个有效的聚类
        # with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        #     cluster_labels = np.array(temp_pcd_obj.cluster_dbscan(eps=0.5, min_points=50))
        # if len(cluster_labels) > 0 and np.max(cluster_labels) >= 0:
        #     valid_clusters_dbscan = cluster_labels[cluster_labels >= 0]
        #     if len(valid_clusters_dbscan) > 0:
        #         largest_cluster_id = np.bincount(valid_clusters_dbscan).argmax()
        #         ind = np.where(cluster_labels == largest_cluster_id)[0]
        #     else:
        #         ind = []
        # else:
        #     ind = []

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

        print(f"  ID: {obj_id:<5} | {status_tag:<40} | "
              f"Pts: {f'{num_pts} -> {num_filtered_pts}':<20} | {obj_label_text}")

        # 生成 3D BBox
        x_min, y_min, z_min = obj_min_pt
        x_max, y_max, z_max = obj_max_pt
        vertices = [
            {"x": float(x_min), "y": float(y_min), "z": float(z_min)},
            {"x": float(x_min), "y": float(y_max), "z": float(z_min)},
            {"x": float(x_max), "y": float(y_max), "z": float(z_min)},
            {"x": float(x_max), "y": float(y_min), "z": float(z_min)},
            {"x": float(x_min), "y": float(y_min), "z": float(z_max)},
            {"x": float(x_min), "y": float(y_max), "z": float(z_max)},
            {"x": float(x_max), "y": float(y_max), "z": float(z_max)},
            {"x": float(x_max), "y": float(y_min), "z": float(z_max)}
        ]

        bboxes_list.append({
            "ins_id": str(int(obj_id)),
            "label": obj_label_text,
            "bounding_box": vertices
        })

        # 生成可视化数据
        aabb = o3d.geometry.AxisAlignedBoundingBox(min_bound=obj_min_pt, max_bound=obj_max_pt)
        aabb.color = (1, 0, 0)
        viz_bboxes.append((aabb, obj_label_text))

    # 保存 Labels JSON
    os.makedirs(os.path.dirname(LABELS_JSON), exist_ok=True)
    with open(LABELS_JSON, 'w') as f:
        json.dump(bboxes_list, f, indent=4)
    print(f"\n[Success] Labels JSON saved to: {LABELS_JSON}\n\n")

    # 可视化 3D BBox
    if VIS_3DBBOX and len(viz_bboxes) > 0:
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

        line_mat = rendering.MaterialRecord()
        line_mat.shader = "unlitLine"
        line_mat.line_width = 2.0

        widget.scene.add_geometry("scene_pcd", pcd, pcd_mat)

        for i, (aabb, label_text) in enumerate(viz_bboxes):
            bbox_name = f"bbox_{i}"
            widget.scene.add_geometry(bbox_name, aabb, line_mat)

            if VIS_LABELS:
                center_pos = aabb.get_center()
                lbl = widget.add_3d_label(center_pos, label_text)
                lbl.color = gui.Color(0.0, 1.0, 0.0, 1.0)

        widget.setup_camera(60, widget.scene.bounding_box, [0, 0, 0])
        print("--- Close the window to continue ---")
        app.run()
        print()


def main(args):
    # 1. 场景对齐
    step1_align_scene()

    # 读取原始点云（用于 Step 2 密度过滤）
    plydata = PlyData.read(SPLAT_PLY_FILE)
    xyz = np.stack([plydata.elements[0][axis] for axis in ["x", "y", "z"]], axis=1)
    instance_labels = np.load(LABELS_FILE)

    # 2. 在原始坐标下过滤噪点簇
    valid_clusters, _ = step2_filter_clusters(xyz, instance_labels)

    # 3. 在对齐坐标系下直接生成包围盒
    step3_generate_and_visualize_bboxes(valid_clusters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=Path, required=True, help="Path to dataset directory")
    parser.add_argument("--sub_masks_dir", type=Path, required=True, help="Path to SAM masks folder")
    parser.add_argument("--output_dir", type=Path, required=True, help="Path to save result files")
    args = parser.parse_args()
    DATASET, OUTPUTS_DIR = args.dataset_dir, args.output_dir

    # 输入文件
    SPARSE_DIR = f"{DATASET}/colmap/sparse/0"
    SPLAT_PLY_FILE = f"{DATASET}/output/ply/splats_step030000.ply"
    COLOR_PLY_FILE = f"{DATASET}/output/cluster_result/color_cluster.ply"
    LABELS_FILE = f"{DATASET}/output/cluster_result/instance_labels.npy"
    MESH_FILE = f"{DATASET}/output/mesh/tsdf_mesh.ply"

    # 输出文件
    ALIGNED_SPLAT_PLY_FILE = f"{DATASET}/aligned_output/ply/aligned_splats_step030000.ply"
    ALIGNED_COLOR_PLY_FILE = f"{DATASET}/aligned_output/cluster_result/aligned_color_cluster.ply"
    ALIGNED_LABELS_FILE = f"{DATASET}/aligned_output/cluster_result/aligned_instance_labels.npy"
    ALIGNED_MESH_FILE = f"{DATASET}/aligned_output/mesh/aligned_tsdf_mesh.ply"

    LABELS_JSON = f"{OUTPUTS_DIR}/labels.json"
    MATCHING_RES_FILE = f"{OUTPUTS_DIR}/matching_res.pt"

    main(args)
