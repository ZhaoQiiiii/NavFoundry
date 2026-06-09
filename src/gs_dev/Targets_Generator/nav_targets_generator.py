#!/usr/bin/env python3

import copy
import json
import math
import os
import pickle
import random
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.patches import FancyArrowPatch, Polygon
from pxr import Usd, UsdGeom
from shapely.geometry import MultiPolygon as ShapelyMultiPolygon
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.validation import make_valid

volume_thr = [0.1, 20]  # 体积阈值
flat_thr = 0.1  # 扁平度阈值
height_thr = [0.2, 2.0]  # 高度阈值
area_thr = 0.8  # 面积占比阈值
cover_thr = 0.75  # 重叠面积比例阈值
banned_labels = ["house"]  # 禁止出现的标签

dist_thr = [2.0, 10.0]  # 相邻目标点之间的距离阈值
offset_pos = 0.5  # 目标点位置偏移量
max_obs_dist = 1.0  # 最大观测距离 (目标点位置 -> 中心点位置)
disturb_pos = [0.2, 0.2, 0.0]  # 目标点位置扰动值


#
# Main Func
#


def read_labels_data(labels_json):
    # Convert labels json to labels data

    with open(labels_json, "r", encoding="utf-8") as file:
        labels = json.load(file)

    label_data = {}
    for item in labels:
        if "label" in item and "bounding_box" in item:
            label = item["label"]
            label = str(label).strip().lower()  # 去除多余空格，统一小写
            label = label.replace("_", " ").replace(
                "  ", " "
            )  # 替换下划线和多余空格为单个空格

            ins_id = item.get("ins_id", "N/A")
            bbox = item["bounding_box"]

            if label not in label_data:  # Necessary!
                label_data[label] = []

            label_data[label].append({"ins_id": ins_id, "bbox": bbox})

    return label_data


def generate_trimesh(load_target):
    meshes = []

    # 1. 打开 USD 文件并加载所有资产
    stage = Usd.Stage.Open(load_target, Usd.Stage.LoadAll)
    unit_scale = UsdGeom.GetStageMetersPerUnit(stage)
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    # 2. 遍历场景中的所有节点
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        # 仅处理类型为 Mesh 的节点
        if prim.IsA(UsdGeom.Mesh):
            world_transform = xform_cache.GetLocalToWorldTransform(prim)
            mat = np.array(world_transform)

            geom = UsdGeom.Mesh(prim)
            pts = geom.GetPointsAttr().Get()
            if not pts:
                continue

            # 坐标变换处理
            local_pts = np.array(pts)
            pts_homo = np.hstack([local_pts, np.ones((local_pts.shape[0], 1))])
            world_pts = (pts_homo @ mat)[:, :3] * unit_scale
            world_pts[:, 0] = -world_pts[:, 0]
            world_pts[:, 1] = -world_pts[:, 1]

            # 面索引处理
            indices = geom.GetFaceVertexIndicesAttr().Get()
            counts = geom.GetFaceVertexCountsAttr().Get()
            if not indices:
                continue
            indices_np = np.array(indices)

            if all(c == 3 for c in counts):  # 如果全是三角形，直接 reshape
                faces = indices_np.reshape(-1, 3)
            else:  # 存在多边形，进行三角化处理
                faces = []
                curr = 0
                for c in counts:
                    for i in range(1, c - 1):
                        faces.append(
                            [
                                indices_np[curr],
                                indices_np[curr + i],
                                indices_np[curr + i + 1],
                            ]
                        )
                    curr += c
                faces = np.array(faces)

            # 将当前 Mesh 添加到列表中
            meshes.append(
                trimesh.Trimesh(vertices=world_pts, faces=faces, process=False)
            )

    # 3. 合并所有提取到的 Mesh
    if not meshes:
        return trimesh.Trimesh()

    full_meshes = meshes[0]
    for m in meshes[1:]:
        full_meshes += m
    return full_meshes


def clean_struc_data(struc_data, labels_data):
    # print(f"场景房间数量: {len(struc_data['rooms'])}")
    # print(f"场景门窗数量: {len(struc_data['holes'])}")
    # print(f"场景墙壁数量: {len(struc_data['walls'])}\n")

    cleaned_struc_data = copy.deepcopy(struc_data)
    labels_data_buffer = copy.deepcopy(labels_data)

    #
    # 1、剔除 rooms 多边形顶点的共线冗余点
    #

    # 使用 Douglas-Peucker 算法简化多边形顶点
    def simplify_polygon_vertices(points, tolerance=0.01):
        if len(points) < 4:
            return points

        # 确保闭合
        if points[0] != points[-1]:
            points = points + [points[0]]

        # 创建并简化多边形
        poly = ShapelyPolygon(points)
        if not poly.is_valid:
            poly = poly.buffer(0)
        simplified_poly = poly.simplify(tolerance, preserve_topology=True)

        # 提取顶点 (排除闭合点)
        return (
            list(simplified_poly.exterior.coords)[:-1]
            if not simplified_poly.is_empty
            else points
        )

    # 开始简化 rooms 多边形
    for room_id, room in enumerate(cleaned_struc_data["rooms"]):
        vertices = room["profile"]
        points = [(float(p[0]), float(p[1])) for p in vertices]
        # print(f"房间 {room_id + 1}: 清洗前顶点数: {len(points)}")

        simplified_points = simplify_polygon_vertices(
            points, tolerance=0.01
        )  # 使用简化算法

        if len(simplified_points) < 4:  # 确保至少4个点
            # print(f"房间 {room_id + 1}: 简化后点太少({len(simplified_points)})，使用原始点")
            simplified_points = points

        cleaned_struc_data["rooms"][room_id]["profile"] = [
            [float(x), float(y)] for x, y in simplified_points
        ]
        # print(f"房间 {room_id + 1}: 原始顶点数 {len(points)} → 简化后 {len(simplified_points)}")

    #
    # 2、生成 rooms & walls ShapelyPolygon 多边形
    #

    # rooms
    rooms_polygons = {}
    room_min_area = 1.0
    for i, room in enumerate(cleaned_struc_data["rooms"]):
        room_polygon = ShapelyPolygon(room["profile"])

        if not room_polygon.is_valid:
            room_polygon = make_valid(room_polygon)
            if isinstance(room_polygon, ShapelyMultiPolygon):
                room_polygon = max(
                    room_polygon.geoms, key=lambda p: p.area
                )  # 选择面积最大多边形作为当前房间的表示

        if room_polygon.area < room_min_area:
            # print(f"房间 {i + 1} 面积 {room_polygon.area:.2f} 小于阈值 {room_min_area}，已跳过")
            continue

        rooms_polygons[i + 1] = room_polygon
    cleaned_struc_data["rooms"] = rooms_polygons  # replace!

    # print(f"创建了 {len(rooms_polygons)} 个房间多边形！")
    # for key, value in rooms_polygons.items():
    #     validity = "有效" if value.is_valid else "无效"
    #     print(f"第{key}个多边形: {validity}, 面积: {value.area:.4f}, 顶点: {value:.4f}")
    # print()

    # walls
    walls_polygons = {}
    for i, wall in enumerate(cleaned_struc_data["walls"]):
        location = wall["location"]
        thickness = wall["thickness"]

        x1, y1 = location[0]
        x2, y2 = location[1]
        dx = x2 - x1
        dy = y2 - y1

        length = np.sqrt(dx**2 + dy**2)
        ux = dx / length if length > 0 else 1
        uy = dy / length if length > 0 else 0
        vx = -uy
        vy = ux

        half_thickness = thickness / 2
        vertices = [
            [x1 + vx * half_thickness, y1 + vy * half_thickness],
            [x2 + vx * half_thickness, y2 + vy * half_thickness],
            [x2 - vx * half_thickness, y2 - vy * half_thickness],
            [x1 - vx * half_thickness, y1 - vy * half_thickness],
        ]

        wall_polygon = ShapelyPolygon(vertices)
        walls_polygons[i + 1] = wall_polygon
    cleaned_struc_data["walls"] = walls_polygons  # replace!

    # print(f"创建了 {len(walls_polygons)} 个墙壁多边形！")
    # for key, value in walls_polygons.items():
    #     validity = "有效" if value.is_valid else "无效"
    #     print(f"第{key}个多边形: {validity}, 面积: {value.area:.4f}, 顶点: {value:.4f}")
    # print()

    #
    # 3、增加 walls polys (based on banned labels)
    #

    new_walls_ids = []  # 在修正 holes bbox 时使用
    for label, items in labels_data_buffer.items():
        if label in banned_labels:
            for hole_item in items:
                cur_keys = list(cleaned_struc_data["walls"].keys())
                start_idx = max(cur_keys) + 1 if cur_keys else 1

                new_walls_polys = generate_walls_polygons(hole_item["bbox"])
                for i, polygon in enumerate(new_walls_polys):
                    cleaned_struc_data["walls"][start_idx + i] = polygon
                    new_walls_ids.append(start_idx + i)
                continue

    # walls_polygons = cleaned_struc_data['walls']
    # print(f"创建了 {len(walls_polygons)} 个墙壁多边形！")
    # for key, value in walls_polygons.items():
    #     validity = "有效" if value.is_valid else "无效"
    #     print(f"第{key}个多边形: {validity}, 面积: {value.area:.4f}, 顶点: {value:.4f}")
    # print()

    #
    # 4、提取 holes bbox
    #

    holes_dict = {}
    ins_ids_list = [
        int(item["ins_id"]) for label in labels_data_buffer.values() for item in label
    ]
    start_id = (max(ins_ids_list) if ins_ids_list else 0) + 1  # 获取 holes 起始编号

    for i, hole in enumerate(cleaned_struc_data["holes"]):
        hole_type = hole["type"].lower()

        # 将 profile 转换为 2D 平面 (垂直于地面) 的四个顶点
        hole_profile = hole["profile"]
        if len(hole_profile) != 4:
            points = np.array(hole_profile)
            min_z, max_z = np.min(points[:, 2]), np.max(
                points[:, 2]
            )  # 获取 hole 最小和最大高度

            # 使用 PCA 找到 XY 平面上的主要方向
            points_xy = points[:, :2]  # 提取 xy 坐标
            cov_matrix = np.cov(points_xy.T)  # 计算协方差矩阵
            eigenvalues, eigenvectors = np.linalg.eig(
                cov_matrix
            )  # 计算特征值和特征向量
            main_direction = eigenvectors[
                :, np.argmax(eigenvalues)
            ]  # 主方向向量 (最大特征值对应的特征向量)
            main_direction = main_direction / np.linalg.norm(
                main_direction
            )  # 归一化主方向向量

            centroid = np.mean(points_xy, axis=0)  # 计算质心
            proj_main = np.dot(
                points_xy - centroid, main_direction
            )  # 计算所有点在主方向上的投影长度

            min_idx = np.argmin(proj_main)  # 投影最小的点索引
            max_idx = np.argmax(proj_main)  # 投影最大的点索引

            endpoint1 = points_xy[min_idx]  # 第一个端点 (x1, y1)
            endpoint2 = points_xy[max_idx]  # 第二个端点 (x2, y2)

            # 创建 2D 平面的四个顶点
            hole["profile"] = [
                [endpoint1[0], endpoint1[1], min_z],
                [endpoint2[0], endpoint2[1], min_z],
                [endpoint2[0], endpoint2[1], max_z],
                [endpoint1[0], endpoint1[1], max_z],
            ]

        # 创建单个 hole 的字典
        bbox = get_bbox_from_plane(hole["profile"], hole["thickness"])
        hole_dict = {"ins_id": start_id, "bbox": bbox}
        start_id += 1

        if hole_type not in holes_dict:
            holes_dict[hole_type] = []  # 为没有标签的 holes 创建空字典
        holes_dict[hole_type].append(hole_dict)

    cleaned_struc_data["holes"] = holes_dict  # replace!

    # for hole_type, items in holes_dict.items():
    #     print(f"{hole_type}: 创建了 {len(items)} 个 holes bbox")
    # print()

    #
    # 5、修正 holes 的 bbox 大小 (使其厚度略大于所属 walls 的厚度)
    #

    walls_polygons = cleaned_struc_data["walls"]
    holes_set = list(set([label for label in cleaned_struc_data["holes"]]))
    for label in holes_set:
        holes_items = cleaned_struc_data["holes"][label]
        for hole_item in holes_items:
            hole_bbox = hole_item["bbox"]
            hole_points = get_bbox_plane(hole_bbox)
            hole_polygon = ShapelyPolygon([(p[0], p[1]) for p in hole_points])

            # 选择与 hole 重叠面积最大的 wall 对其 bbox 进行修正
            intersect_walls = []
            for wall_id, wall_poly in walls_polygons.items():
                if hole_polygon.intersects(wall_poly):
                    intersect = hole_polygon.intersection(wall_poly)  # 计算相交区域
                    if intersect.area > 0:
                        intersect_walls.append(
                            {
                                "wall_id": wall_id,
                                "wall_poly": wall_poly,
                                "intersect_area": intersect.area,
                                "is_new_wall": wall_id in new_walls_ids,
                            }
                        )

            if not intersect_walls:
                continue
            intersect_walls.sort(
                key=lambda x: (-x["is_new_wall"], -x["intersect_area"])
            )  # 复合键排序
            selected_wall = intersect_walls[0]
            wall_poly = selected_wall["wall_poly"]

            # 计算 walls 的中心点, 厚度, 方向向量
            coords = list(wall_poly.exterior.coords)
            wall_p0 = np.array(coords[0])
            wall_p1 = np.array(coords[1])
            wall_p2 = np.array(coords[2])
            wall_p3 = np.array(coords[3])
            wall_center = (wall_p0 + wall_p1 + wall_p2 + wall_p3) / 4.0  # 中心点

            wall_length1 = np.linalg.norm(wall_p1 - wall_p0)
            wall_length2 = np.linalg.norm(wall_p2 - wall_p1)
            thickness = round(
                wall_length1 if wall_length1 <= wall_length2 else wall_length2, 2
            )
            new_thickness = thickness + 0.05  # 厚度

            wall_main_dir = (
                wall_p2 - wall_p1 if wall_length1 <= wall_length2 else wall_p1 - wall_p0
            )
            wall_main_dir = wall_main_dir / np.linalg.norm(wall_main_dir)  # 方向向量

            # 计算 holes 的长度
            xs, ys, zs = get_bbox_coords(hole_bbox)
            z_min, z_max = min(zs), max(zs)

            hole_p0 = np.array([hole_points[0][0], hole_points[0][1], z_min])
            hole_p1 = np.array([hole_points[1][0], hole_points[1][1], z_min])
            hole_p2 = np.array([hole_points[2][0], hole_points[2][1], z_min])
            # hole_p3 = np.array([hole_points[3][0], hole_points[3][1], z_min])

            hole_length1 = np.linalg.norm(hole_p1 - hole_p0)
            hole_length2 = np.linalg.norm(hole_p2 - hole_p1)
            hole_length = max(hole_length1, hole_length2)

            # 计算 holes 中心点在 wall 方向向量上的投影点
            hole_center_x, hole_center_y, hole_center_z = get_bbox_center(hole_bbox)
            hole_center = np.array([hole_center_x, hole_center_y])
            proj_length = np.dot(hole_center - wall_center[:2], wall_main_dir[:2])
            hole_center_proj = np.array(
                wall_center[:2] + proj_length * wall_main_dir[:2], dtype=np.float64
            )

            # 计算 holes 在 wall 方向向量上的 2D 平面 (profile)
            dir_vec = np.array(wall_main_dir[:2], dtype=np.float64)
            half_len = float(hole_length) / 2.0
            endpoint1 = hole_center_proj + half_len * dir_vec
            endpoint2 = hole_center_proj - half_len * dir_vec

            hole_profile = [
                [endpoint1[0], endpoint1[1], z_min],
                [endpoint2[0], endpoint2[1], z_min],
                [endpoint2[0], endpoint2[1], z_max],
                [endpoint1[0], endpoint1[1], z_max],
            ]

            # 根据 profile 和 thickness 计算新的 hole bbox，并存放在 struc_data 中
            bbox = get_bbox_from_plane(hole_profile, new_thickness)
            hole_item["bbox"] = bbox

    return cleaned_struc_data


def clean_labels_data(labels_data, struc_data):
    # print(f"已读取 labels_data, 原始标签数: {len(labels_data)}")

    cleaned_labels_data = copy.deepcopy(labels_data)
    struc_data_buffer = copy.deepcopy(struc_data)  # 注意: 此处为 cleaned_struc_data

    #
    # 1、剔除无效 items
    #

    holes_set = list(set([label for label in struc_data_buffer["holes"]]))
    for label, items in list(cleaned_labels_data.items()):
        if label in holes_set:
            continue

        valid_items = []
        for item in items:
            bbox = item["bbox"]
            # ins_id = item["ins_id"]

            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
            x_center, y_center, z_center = get_bbox_center(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            size_z = max(z_coords) - min(z_coords)

            area = size_x * size_y
            volume = size_x * size_y * size_z
            mean_z = np.mean(z_coords)

            if volume < volume_thr[0] or volume > volume_thr[1]:  # 体积
                # print(f"已剔除体积过小或过大的 item, {label}: {ins_id}")
                continue

            if size_x < flat_thr or size_y < flat_thr or size_z < flat_thr:  # 扁平度
                # print(f"已剔除扁平度过小的 item, {label}: {ins_id}")
                continue

            if mean_z < height_thr[0] or mean_z > height_thr[1]:  # 高度
                # print(f"已剔除高度过低或过高的 item, {label}: {ins_id}")
                continue

            if label in banned_labels:  # 禁止出现
                # print(f"已剔除禁止出现的 item, {label}: {ins_id}")
                continue

            center_flag = False
            for room_id, room_poly in struc_data_buffer["rooms"].items():
                if room_poly.contains(Point(x_center, y_center)):
                    center_flag = True
                    break
            if not center_flag:  # 中心位置
                # print(f"已剔除中心不位于任何 rooms 内的 item, {label}: {ins_id}")
                continue

            area_flag = True
            for room_id, room_poly in struc_data_buffer["rooms"].items():
                center = Point(x_center, y_center)
                if room_poly.contains(center) and area / room_poly.area > area_thr:
                    area_flag = False
                    break
            if not area_flag:  # 面积占比
                # print(f"已剔除面积占比过大的 item, {label}: {ins_id}")
                continue

            valid_items.append(item)

        if valid_items:
            cleaned_labels_data[label] = valid_items
        else:
            del cleaned_labels_data[label]

    # print(f"已剔除无效 items，当前标签数: {len(cleaned_labels_data)}")
    # for label, items in list(cleaned_labels_data.items()):
    #     print(f"label: {label}, items: {items}")

    #
    # 2、消除重叠面积过大 items
    #

    # 将 cleaned_labels_data 中的 items 铺开，并按照 area 从大到小排序
    sorted_items = []
    for label, items in cleaned_labels_data.items():
        if label in holes_set:
            continue

        for item in items:
            bbox = item["bbox"]

            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            area = size_x * size_y

            sorted_items.append({"label": label, "item": item, "area": area})
    sorted_items.sort(key=lambda x: x["area"], reverse=True)

    # 检查两两 bbox 的重叠面积，大于阈值则选择面积较大者
    def compute_max_cover_ratio(bbox1, bbox2):
        xs1, ys1, zs1 = get_bbox_coords(bbox1)
        x1_min, x1_max = min(xs1), max(xs1)
        y1_min, y1_max = min(ys1), max(ys1)

        xs2, ys2, zs2 = get_bbox_coords(bbox2)
        x2_min, x2_max = min(xs2), max(xs2)
        y2_min, y2_max = min(ys2), max(ys2)

        # 计算交集
        inter_x1 = max(x1_min, x2_min)
        inter_y1 = max(y1_min, y2_min)
        inter_x2 = min(x1_max, x2_max)
        inter_y2 = min(y1_max, y2_max)

        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)

        # 返回两个 bbox 被覆盖的比例中的最大值
        ratio1 = inter_area / area1 if area1 > 0 else 0.0
        ratio2 = inter_area / area2 if area2 > 0 else 0.0
        return max(ratio1, ratio2)

    kept_items = []
    for cur_item in sorted_items:
        cur_bbox = cur_item["item"]["bbox"]
        cur_area = cur_item["area"]

        should_add = True
        indices_to_remove = []

        # 检查与所有已保留 bbox 的重叠
        for i, kept_item in enumerate(kept_items):
            kept_bbox = kept_item["item"]["bbox"]
            kept_area = kept_item["area"]

            max_cover_ratio = compute_max_cover_ratio(
                kept_bbox, cur_bbox
            )  # 计算最大覆盖比例

            if max_cover_ratio > cover_thr:
                if cur_area > kept_area:
                    indices_to_remove.append(i)
                else:
                    should_add = False
                    break

        if should_add:  # 如果决定添加当前bbox，先移除所有被它"取代"的较小bbox
            for i in sorted(
                indices_to_remove, reverse=True
            ):  # 从后往前移除，避免索引错乱
                kept_items.pop(i)
            kept_items.append(cur_item)

    kept_items.sort(key=lambda x: x["area"], reverse=True)  # 按面积从大到小排序输出

    # 将 kept_items 重组回 cleaned_labels_data
    cleaned_labels_data = {}
    for item in kept_items:
        label = item["label"]
        if label not in cleaned_labels_data:
            cleaned_labels_data[label] = []
        cleaned_labels_data[label].append(item["item"])

    # print(f"已合并同场景 items，当前标签数: {len(cleaned_labels_data)}")
    # for label, items in list(cleaned_labels_data.items()):
    #     print(f"label: {label}, items: {items}")

    #
    # 3、向 labels data 中添加 struc data 中的 holes 标签
    #

    for label in holes_set:
        cleaned_labels_data[label] = struc_data_buffer["holes"][label]

    # print(f"已保留或添加 struc_data 中的 holes 标签，当前标签数: {len(cleaned_labels_data)}")
    # for label, items in list(cleaned_labels_data.items()):
    #     print(f"label: {label}, items: {items}")

    return cleaned_labels_data


def generate_targets_path(
    labels_data, struc_data, targets_num, meshes=None, intersector=None
):
    # Note: Cleaning data before generation
    labels_data_buffer = copy.deepcopy(labels_data)
    struc_data_buffer = copy.deepcopy(struc_data)

    #
    # 1. 随机生成初始位置
    #

    start_pos = None
    max_attempts = 20
    start_height = 1.50

    rooms = list(struc_data_buffer["rooms"].items())
    random.shuffle(rooms)

    def get_random_point(polygon, min_distance=1.5):
        for _ in range(100):
            min_x, min_y, max_x, max_y = polygon.bounds
            x = random.uniform(min_x, max_x)
            y = random.uniform(min_y, max_y)
            point = Point(x, y)

            if (
                polygon.contains(point)
                and polygon.boundary.distance(point) >= min_distance
            ):
                return [x, y]

        centroid = polygon.centroid
        return [centroid.x, centroid.y]

    for room_id, room_poly in rooms:
        for attempt in range(max_attempts):
            # Get sample point
            valid_pos = True
            random_point = get_random_point(room_poly)
            sample_pos = [random_point[0], random_point[1], start_height]

            # Check bbox
            if valid_pos:
                for label, items in labels_data_buffer.items():
                    for item in items:
                        if check_bbox_inside(sample_pos, item["bbox"], dimension="3D"):
                            valid_pos = False
                            break
                    if not valid_pos:
                        break

            # Check meshes distance
            if meshes is not None:
                distance = trimesh.proximity.signed_distance(meshes, [sample_pos])[0]
                if distance < 0.2:
                    valid_pos = False

            if valid_pos:
                start_pos = sample_pos
                break

        if start_pos:
            break

    if start_pos is None:
        return []

    #
    # 2. 抽样生成目标点路径
    #

    # <标签抽样规则>
    # 1: 同一个 item 不会被重复选中
    # 2: item 数量少于目标点数量，则以选中的 items 数量为准

    # <有效性检查>
    # 1: 位置检查 (检查上个一目标点是否位于当前 item bbox 中)
    # 2: 可视性检查 (检查上个一目标点与当前 item bbox 之间的可视性)
    # 3: 安全性检查 (检查当前生成的目标点在扰动矩形区域内是否安全)
    # 4: 距离检查 (检查上一个目标点与当前目标点之间的距离)

    # <节点数据组成>
    # id: 节点序号 (起点为0)
    # pos: 将当前位置与 bbox 中心连线与 bbox 的相交点，往回偏移预设位移量的点
    # yaw: pos 朝向对应 item bbox 中心的角度
    # item: 节点对应的 item

    start_node = {"id": 0, "pos": start_pos, "item": None}
    targets_path = [start_node]  # 添加起始位置

    labels_list = [
        label for label, item in labels_data_buffer.items()
    ]  # 获取当前所有标签 (string set)
    count = 0  # 计数已选中的 items
    selected_items_set = set()  # 记录已选中的 items ids
    last_pos = start_pos  # 记录上一个目标点的位置

    while count < targets_num:
        found_new_item = False  # 标记本轮依次遍历所有标签时，是否找到新的 item (允许具有相同标签的不同 item 可以被选中)

        random_labels = labels_list.copy()
        random.shuffle(random_labels)  # 增加 labels 随机性

        for label in random_labels:
            if count >= targets_num:
                break

            items = labels_data_buffer[label]
            random.shuffle(items)  # 增加 items 随机性

            for item in items:
                item_id = item["ins_id"]
                if item_id in selected_items_set:
                    continue

                # Check 1: 位置检查 (using bbox)
                if check_bbox_inside(last_pos, item["bbox"]):
                    continue

                # Check 2: 距离检查
                cur_pos = calculate_target_pos(last_pos, item)
                distance = float(
                    np.linalg.norm(np.array(cur_pos) - np.array(last_pos))
                )  # 3D Dist
                # distance = float(np.linalg.norm(np.array(cur_pos[:2]) - np.array(last_pos[:2])))  # 2D Dist
                if distance < dist_thr[0] or distance > dist_thr[1]:
                    continue

                # Check 3: 可视性检查
                if intersector is not None:
                    if not check_visibility_meshes(last_pos, item, intersector):
                        continue
                else:
                    if not check_visibility_meta(
                        last_pos, item, struc_data, labels_data
                    ):
                        continue

                # 构造路径节点 (id + pos + yaw + item)
                cur_center = get_bbox_center(item["bbox"])  # 3D center point
                cur_yaw = calculate_target_yaw(
                    cur_pos, [cur_center[0], cur_center[1]]
                )  # yaw
                selected_item = {
                    "label": label,
                    "ins_id": item["ins_id"],
                    "bbox": item["bbox"],
                }  # item
                node = {
                    "id": count + 1,
                    "pos": cur_pos,
                    "yaw": cur_yaw,
                    "item": selected_item,
                }
                targets_path.append(node)

                # 更新数据
                last_pos = cur_pos
                selected_items_set.add(item_id)
                count += 1
                found_new_item = True
                break

            if count >= targets_num:
                break
        if not found_new_item:
            break

    return targets_path


def targets_path_to_txt(path):
    # Convert target paths to txt (targets path --> all_tasks)

    # 5                                                     # 总行数
    # 0.00 0.00 1.50                                        # 初始位置
    # 2.687 1.359 1.500 0.00 0.00 0.20 0.00 0.00 0.471      # 目标点1
    # 4.526 -2.434 1.500 0.00 0.00 0.20 0.00 0.00 -1.115    # 目标点2
    # -0.584 -3.389 1.500 0.00 0.00 0.20 0.00 0.00 -2.957   # 目标点3
    # -2.505 -2.127 1.500 0.00 0.00 0.20 0.00 0.00 2.588    # 目标点4

    # 总行数
    txt_content = [str(len(path))]

    # 初始位置  # 格式：x y z yaw
    start_node = path[0]
    start_pos = start_node["pos"]
    txt_content.append(f"{start_pos[0]:.2f} {start_pos[1]:.2f} {start_pos[2]:.2f}")

    # 目标点  # 格式：x y z x_range y_range z_range roll pitch yaw
    for i in range(1, len(path)):
        node = path[i]
        target_pos = node["pos"]
        target_yaw = node["yaw"]
        line = (
            f"{target_pos[0]:.3f} {target_pos[1]:.3f} {target_pos[2]:.3f} "
            f"{disturb_pos[0]:.2f} {disturb_pos[1]:.2f} {disturb_pos[2]:.2f} "
            f"0.00 0.00 {target_yaw:.3f}"
        )
        txt_content.append(line)

    targets_txt = "\n".join(txt_content)
    return targets_txt


def plot_floor_plan(
    labels_data,
    struc_data,
    targets_path,
    scene_name,
    image_png_path=None,
    image_pickle_path=None,
):
    fig, ax = plt.subplots(figsize=(16, 10))

    #
    # Rooms
    #

    # colors_rooms = plt.get_cmap('tab10')(np.linspace(0, 1, min(10, len(struc_data["rooms"]))))
    colors_rooms = plt.get_cmap("tab10")(np.linspace(0, 1, len(struc_data["rooms"])))

    for i, room in struc_data["rooms"].items():
        vertices = list(room.exterior.coords)
        polygon = Polygon(
            vertices,
            closed=True,
            alpha=0.5,
            linewidth=2,
            zorder=1,
            label=f"room {i}",
            facecolor=colors_rooms[i % len(colors_rooms)],
            edgecolor=colors_rooms[i % len(colors_rooms)],
        )
        ax.add_patch(polygon)

        for j, vertex in enumerate(vertices):
            ax.plot(
                vertex[0],
                vertex[1],
                "o",
                color=colors_rooms[i % len(colors_rooms)],
                markersize=4,
            )

    #
    # Walls
    #

    colors_walls = "grey"
    for i, wall in struc_data["walls"].items():
        vertices = list(wall.exterior.coords)
        wall_polygon = Polygon(
            vertices,
            closed=True,
            facecolor=colors_walls,
            edgecolor="grey",
            linewidth=1,
            alpha=1,
            zorder=2,
            label="wall",
        )
        ax.add_patch(wall_polygon)

        # Show ID
        # center_x, center_y = wall.centroid.x, wall.centroid.y
        # ax.text(center_x, center_y, f"{i}", color='blue', fontsize=12,
        #         fontweight='bold', ha='center', va='center', zorder=500)

    #
    # Path
    #

    # Nodes
    for i, node in enumerate(targets_path):
        color = "red" if node["id"] == 0 else "green"
        label = "start" if node["id"] == 0 else "target"
        markersize = 8 if node["id"] == 0 else 6

        # pos
        ax.plot(
            node["pos"][0],
            node["pos"][1],
            marker="o",
            color=color,
            markersize=markersize,
            linestyle="none",
            zorder=500,
            label=label,
        )

        # yaw
        if i > 0:
            cur_pos = np.array([node["pos"][0], node["pos"][1]])
            yaw_rad = node["yaw"]
            dir_vec = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])

            arrow_length = 0.5
            arrow_end = cur_pos + dir_vec * arrow_length
            arrow = FancyArrowPatch(
                cur_pos,
                arrow_end,
                arrowstyle="->",
                color="green",
                linewidth=1.5,
                linestyle="--",
                mutation_scale=12,
                zorder=500,
            )
            ax.add_patch(arrow)

    # Lines
    for i in range(len(targets_path) - 1):
        start_pos = targets_path[i]["pos"]
        end_pos = targets_path[i + 1]["pos"]
        arrow = FancyArrowPatch(
            start_pos,
            end_pos,
            arrowstyle="->",
            color="orange",
            linewidth=1.5,
            mutation_scale=12,
            zorder=500,
        )
        ax.add_patch(arrow)

    # Items
    items_id = []
    for node in targets_path:
        if node["id"] == 0:
            continue

        center_x, center_y, center_z = get_bbox_center(node["item"]["bbox"])
        items_id.append(node["item"]["ins_id"])

        width = 0.8
        height = 0.5
        angle = 0

        t = np.linspace(0, 2 * np.pi, 100)
        ellipse_x = (
            center_x
            + width * np.cos(t) * np.cos(angle)
            - height * np.sin(t) * np.sin(angle)
        )
        ellipse_y = (
            center_y
            + width * np.cos(t) * np.sin(angle)
            + height * np.sin(t) * np.cos(angle)
        )

        ax.plot(
            ellipse_x, ellipse_y, color="red", linestyle="--", alpha=0.7, linewidth=1.5
        )
        ax.text(
            center_x,
            center_y + 0.3,
            f"{node['id']}",
            color="red",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=500,
        )

    #
    # Labels
    #

    plot_labels = True
    holes_set = list(set([label for label in struc_data["holes"]]))
    if plot_labels:
        for label, items in labels_data.items():
            for idx, item in enumerate(items):
                bbox = item["bbox"]
                ins_id = item["ins_id"]

                if len(bbox) >= 4:
                    bottom_x = [bbox[i]["x"] for i in range(4)]
                    bottom_y = [bbox[i]["y"] for i in range(4)]

                    center_x = sum(bottom_x) / 4
                    center_y = sum(bottom_y) / 4

                    # 按角度排序，确保多边形正确闭合
                    angles = [
                        np.arctan2(bottom_y[i] - center_y, bottom_x[i] - center_x)
                        for i in range(4)
                    ]
                    sorted_indices = np.argsort(angles)

                    sorted_x = [bottom_x[i] for i in sorted_indices]
                    sorted_y = [bottom_y[i] for i in sorted_indices]

                    vertices = list(zip(sorted_x, sorted_y))

                    if label in holes_set:
                        items_polygon = Polygon(
                            vertices,
                            closed=True,
                            facecolor="none",
                            edgecolor="black",
                            linewidth=1.5,
                            alpha=1,
                            zorder=300,
                        )
                    else:
                        items_polygon = Polygon(
                            vertices,
                            closed=True,
                            facecolor="none",
                            edgecolor="black",
                            linewidth=1.5,
                            alpha=1,
                            zorder=300,
                        )
                    ax.add_patch(items_polygon)

                    label_text_color = "red" if ins_id in items_id else "black"
                    # ax.text(center_x, center_y, f'{ins_id}', color=label_text_color, fontsize=6,
                    #         fontweight='bold', ha='center', va='center', zorder=300)
                    ax.text(
                        center_x,
                        center_y,
                        f"{label}",
                        color=label_text_color,
                        fontsize=6,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=300,
                    )

    # Plot Configuration
    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.set_title(scene_name)
    ax.grid(True, alpha=1)

    def process_legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0.0,
        )

    process_legend(ax)
    ax.set_aspect("equal", adjustable="box")

    # Save Polt Png & Pickle
    if image_png_path:
        plt.savefig(image_png_path, dpi=300, bbox_inches="tight")

    if image_pickle_path:
        with open(image_pickle_path, "wb") as file:
            pickle.dump(fig, file)  # type: ignore

    plt.close(fig)
    return fig


def generate_prompts(group_id, targets_path):
    start_yaw = 0.0
    prompts = ["Group " + str(group_id)]

    for i in range(len(targets_path) - 1):
        cur_yaw = math.degrees(start_yaw if i == 0 else targets_path[i]["yaw"])
        next_yaw = math.degrees(targets_path[i + 1]["yaw"])
        yaw_diff = (next_yaw - cur_yaw + 180) % 360 - 180  # Norm (-180 ~ 180)

        if 30 < yaw_diff <= 60:
            direction = "front-left"
        elif 60 < yaw_diff <= 90:
            direction = "left"
        elif 90 < yaw_diff <= 150:
            direction = "rear-left"

        elif -60 <= yaw_diff < -30:
            direction = "front-right"
        elif -90 <= yaw_diff < -60:
            direction = "right"
        elif -150 <= yaw_diff < -90:
            direction = "rear-right"

        elif -30 <= abs(yaw_diff) <= 30:
            direction = "front"
        else:  # 150 < yaw_diff <= 180 or -180 <= yaw_diff < 150
            direction = "rear"

        next_id = targets_path[i + 1]["item"]["ins_id"]
        next_label = targets_path[i + 1]["item"]["label"]
        prompts.append(f"Move to the {direction} {next_label} #{next_id}")

    prompts_txt = "\n".join(prompts)
    return prompts_txt


#
# Tool Func
#


def generate_walls_polygons(bbox):
    # Based on <bounging box> to generate <walls polygons> (For banned labels)

    x_coords, y_coords, z_coords = get_bbox_coords(bbox)
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    # z_min, z_max = min(z_coords), max(z_coords)

    walls_polygons = []
    wall_thickness = 0.2
    half_thickness = wall_thickness / 2

    # 1. 底部墙壁 (南)
    polygon1 = [
        [x_min, y_min - half_thickness],
        [x_max, y_min - half_thickness],
        [x_max, y_min + half_thickness],
        [x_min, y_min + half_thickness],
        [x_min, y_min - half_thickness],
    ]
    walls_polygons.append(ShapelyPolygon(polygon1))

    # 2. 右侧墙壁 (东)
    polygon2 = [
        [x_max - half_thickness, y_min],
        [x_max + half_thickness, y_min],
        [x_max + half_thickness, y_max],
        [x_max - half_thickness, y_max],
        [x_max - half_thickness, y_min],  # 闭合多边形
    ]
    walls_polygons.append(ShapelyPolygon(polygon2))

    # 3. 顶部墙壁 (北)
    polygon3 = [
        [x_max, y_max - half_thickness],
        [x_min, y_max - half_thickness],
        [x_min, y_max + half_thickness],
        [x_max, y_max + half_thickness],
        [x_max, y_max - half_thickness],  # 闭合多边形
    ]
    walls_polygons.append(ShapelyPolygon(polygon3))

    # 4. 左侧墙壁 (西)
    polygon4 = [
        [x_min + half_thickness, y_max],
        [x_min - half_thickness, y_max],
        [x_min - half_thickness, y_min],
        [x_min + half_thickness, y_min],
        [x_min + half_thickness, y_max],  # 闭合多边形
    ]
    walls_polygons.append(ShapelyPolygon(polygon4))

    return walls_polygons


def check_visibility_meshes(cur_pos, next_item, intersector):
    bbox = next_item["bbox"]

    # bbox 中心点
    center_x, center_y, center_z = get_bbox_center(bbox)
    check_points = [center_x, center_y, center_z]

    # bbox 顶点
    xs, ys, zs = get_bbox_coords(bbox)
    for x in xs:
        for y in ys:
            for z in zs:
                check_points.append([x, y, z])

    check_points = [get_bbox_center(bbox)]

    # 开始检查
    for next_pos in check_points:
        if check_ray_collision(cur_pos, next_pos, intersector):
            return True
    return False


def check_visibility_meta(cur_pos, next_item, struc_data, labels_data):
    # 检查 cur_pos 与 next_item 之间的可视性
    next_bbox = next_item["bbox"]
    next_item_id = next_item["ins_id"]

    def check_ray_validity(
        cur_pos, next_pos, next_item_id, struc_data, labels_data, sample_step=0.1
    ):
        # 检查两点之间射线的有效性

        # 提取 rooms & walls & holes polygons
        rooms_polygons = list(struc_data["rooms"].values())
        walls_polygons = list(struc_data["walls"].values())

        holes_polygons = []
        holes_set = list(set([label for label in struc_data["holes"]]))
        for label, items in labels_data.items():
            if label in holes_set:
                for item in items:
                    # 特殊处理: 当前 item 只有被选中时才可视，其他情况下不可视
                    if label == "window" and item["ins_id"] != next_item_id:
                        continue
                    # if label == 'door' and item['ins_id'] != next_item_id: continue

                    points_plane = get_bbox_plane(item["bbox"])
                    holes_polygons.append(
                        ShapelyPolygon([(p[0], p[1]) for p in points_plane])
                    )

        # 采样点检查
        # case1: inside labels bboxes -> False
        # case2: inside walls and inside holes -> True (holes accessible)
        # case3: inside walls and outside holes -> False (walls blocking)
        # case4: inside rooms and outside walls -> True (free space in rooms)
        # case5: outside rooms and outside walls -> False (external space)

        line_length = float(np.linalg.norm(np.array(cur_pos) - np.array(next_pos)))
        num_samples = max(2, int(line_length / sample_step) + 1)
        for i in range(num_samples):
            t = i / (num_samples - 1) if num_samples > 1 else 0
            sample_x = cur_pos[0] + t * (next_pos[0] - cur_pos[0])
            sample_y = cur_pos[1] + t * (next_pos[1] - cur_pos[1])
            sample_z = cur_pos[2] + t * (next_pos[2] - cur_pos[2])
            sample_pos = [sample_x, sample_y, sample_z]
            sample_point = Point(sample_x, sample_y)

            for label, items in labels_data.items():
                if label in holes_set:
                    continue
                for item in items:
                    if item["ins_id"] == next_item_id:
                        continue
                    if check_bbox_inside(sample_pos, item["bbox"]):
                        return False  # case1

            in_any_wall = False
            for wall_poly in walls_polygons:
                if wall_poly.contains(sample_point):
                    in_any_wall = True
                    break

            if in_any_wall:
                in_any_hole = False
                for hole_poly in holes_polygons:
                    if hole_poly.contains(sample_point):
                        in_any_hole = True
                        break
                if not in_any_hole:
                    return False  # case3
                continue

            in_any_room = False
            for room_poly in rooms_polygons:
                if room_poly.contains(sample_point):
                    in_any_room = True
                    break
            if not in_any_room:
                return False  # case5

        return True  # case2 or case4

    # 设置采样点
    sample_points = [get_bbox_center(next_bbox)]
    for point in sample_points:
        if check_ray_validity(cur_pos, point, next_item_id, struc_data, labels_data):
            return True
    return False


def check_ray_collision(cur_pos, next_pos, intersector):
    # 检查射线碰撞 (判断第一个碰撞点的信息)

    ray_origin = np.array(cur_pos)
    ray_vec = np.array(next_pos) - ray_origin
    ray_len = float(np.linalg.norm(ray_vec))
    if ray_len < 1e-6:
        return True

    locations, _, _ = intersector.intersects_location(
        ray_origins=[ray_origin], ray_directions=[ray_vec / ray_len]
    )

    if len(locations) > 0:
        min_dist = np.min(np.linalg.norm(locations - ray_origin, axis=1))
        if min_dist < (ray_len - 1e-4):
            return False
    return True


def check_bbox_inside(point, bbox, dimension="3D"):
    x_coords, y_coords, z_coords = get_bbox_coords(bbox)
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    min_z, max_z = min(z_coords), max(z_coords)

    epsilon = 1e-6
    point_x, point_y, point_z = point
    inside_x = min_x - epsilon <= point_x <= max_x + epsilon
    inside_y = min_y - epsilon <= point_y <= max_y + epsilon
    inside_z = min_z - epsilon <= point_z <= max_z + epsilon

    if dimension == "2D":
        return inside_x and inside_y
    elif dimension == "3D":
        return inside_x and inside_y and inside_z
    else:
        return False


def get_bbox_coords(bbox):
    x_coords = [point["x"] for point in bbox]
    y_coords = [point["y"] for point in bbox]
    z_coords = [point["z"] for point in bbox]
    return [x_coords, y_coords, z_coords]


def get_bbox_center(bbox):
    if not bbox or len(bbox) < 4:
        return 0, 0, 0

    first_point = bbox[0]

    if "z" in first_point:  # 3D
        xs = [p["x"] for p in bbox]
        ys = [p["y"] for p in bbox]
        zs = [p["z"] for p in bbox]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        center_z = sum(zs) / len(zs)
        return center_x, center_y, center_z

    else:  # 2D
        xs = [p["x"] for p in bbox]
        ys = [p["y"] for p in bbox]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        center_z = 1.0
        return center_x, center_y, center_z


def get_bbox_plane(bbox):
    # Get sorted point of bbox plane (Anti-ClockWise)

    points = [(p["x"], p["y"], p["z"]) for p in bbox]
    min_z = min(p["z"] for p in bbox)
    points_plane = [p for p in points if abs(p[2] - min_z) < 1e-6]

    centroid_x = sum(p[0] for p in points_plane) / len(points_plane)
    centroid_y = sum(p[1] for p in points_plane) / len(points_plane)

    def angle_from_centroid(point):
        return math.atan2(point[1] - centroid_y, point[0] - centroid_x)

    points_plane_sorted = sorted(
        points_plane, key=angle_from_centroid
    )  # 按角度逆时针排序
    return points_plane_sorted


def get_bbox_from_plane(profile, thickness, tolerance=1e-6):
    # 根据垂直于地面的 2D 平面 (profile) 生成 bbox

    points = np.array(profile)
    min_z, max_z = np.min(points[:, 2]), np.max(points[:, 2])

    # 使用容差查找底面点
    bottom_indices = np.where(np.abs(points[:, 2] - min_z) < tolerance)[0]

    # 确保有足够的底面点
    if len(bottom_indices) < 2:
        # 如果找不到足够多的点，使用 z 值最小的两个点
        z_sorted_indices = np.argsort(points[:, 2])
        bottom_indices = z_sorted_indices[:2]

    idx1, idx2 = bottom_indices[0], bottom_indices[1]
    endpoint1, endpoint2 = points[idx1], points[idx2]  # 寻找 2D 平面底部两个端点

    x1, y1 = endpoint1[0], endpoint1[1]
    x2, y2 = endpoint2[0], endpoint2[1]
    z1, z2 = min_z, max_z

    dx = x2 - x1
    dy = y2 - y1
    length = np.sqrt(dx**2 + dy**2)

    ux = dx / length if length > 0 else 1  # 主方向向量
    uy = dy / length if length > 0 else 0

    vx = -uy  # 垂直方向向量
    vy = ux

    half_thickness = thickness / 2.0
    vertices = [
        [x1 + vx * half_thickness, y1 + vy * half_thickness, z1],  # 底面左下后
        [x2 + vx * half_thickness, y2 + vy * half_thickness, z1],  # 底面右下后
        [x2 - vx * half_thickness, y2 - vy * half_thickness, z1],  # 底面右下前
        [x1 - vx * half_thickness, y1 - vy * half_thickness, z1],  # 底面左下前
        [x1 + vx * half_thickness, y1 + vy * half_thickness, z2],  # 顶面左上后
        [x2 + vx * half_thickness, y2 + vy * half_thickness, z2],  # 顶面右上后
        [x2 - vx * half_thickness, y2 - vy * half_thickness, z2],  # 顶面右上前
        [x1 - vx * half_thickness, y1 - vy * half_thickness, z2],  # 顶面左上前
    ]

    bbox = []
    for vertex in vertices:
        bbox.append({"x": vertex[0], "y": vertex[1], "z": vertex[2]})

    return bbox


def calculate_target_pos(cur_pos, item, offset_pos=0.5, max_obs_dist=2.0):
    # 1. 提取 BBox 边界信息
    bbox = item["bbox"]
    x_range, y_range, z_range = get_bbox_coords(bbox)
    x_min, x_max = min(x_range), max(x_range)
    y_min, y_max = min(y_range), max(y_range)
    z_min, z_max = min(z_range), max(z_range)

    next_center = get_bbox_center(bbox)

    # 2. 计算 2D 方向向量
    cur_pos_2d = np.array([cur_pos[0], cur_pos[1]], dtype=np.float64)
    next_center_2d = np.array([next_center[0], next_center[1]], dtype=np.float64)

    segment_vec = next_center_2d - cur_pos_2d
    segment_len = np.linalg.norm(segment_vec)

    if segment_len < 1e-6:
        return cur_pos

    segment_dir = segment_vec / segment_len

    # 3. 寻找射线与 2D BBox 矩形边界的交点
    intersect_t = float("inf")
    faces = [(0, x_min), (0, x_max), (1, y_min), (1, y_max)]

    for axis_idx, plane_val in faces:
        if abs(segment_dir[axis_idx]) < 1e-10:
            continue

        # 计算射线到达边界的参数 t
        t = (plane_val - cur_pos_2d[axis_idx]) / segment_dir[axis_idx]

        # t 必须在当前位置和中心点之间
        if 0 <= t <= segment_len:
            other_axis = 1 - axis_idx
            point_val = cur_pos_2d[other_axis] + t * segment_dir[other_axis]

            limits = [y_min, y_max] if axis_idx == 0 else [x_min, x_max]
            if limits[0] - 1e-4 <= point_val <= limits[1] + 1e-4:
                if t < intersect_t:
                    intersect_t = t

    # 如果没找到交点，则取边缘位置
    closest_t = intersect_t if intersect_t != float("inf") else segment_len

    # 4. 计算理想的观测距离 (Desired distance)
    width = x_max - x_min
    height = y_max - y_min
    diag_dist_2d = np.sqrt(width**2 + height**2)
    dist_desired = min((diag_dist_2d / 2.0) + offset_pos, 1.5)

    # 5. 计算从中心点向后退的距离
    dist_intersect_to_center = segment_len - closest_t
    back_off_dist = dist_desired - dist_intersect_to_center
    back_off_dist = min(back_off_dist, max_obs_dist)

    target_t = np.clip(closest_t - back_off_dist, 0, closest_t)
    target_pos_2d = cur_pos_2d + target_t * segment_dir

    # 6. 计算高度 (Z 轴逻辑保持你的原样)
    mean_z = (z_min + z_max) / 2.0
    target_z = mean_z if mean_z > 1.0 else (z_max + 0.1)
    target_z = np.clip(target_z, 1.0, 1.5)

    return [float(target_pos_2d[0]), float(target_pos_2d[1]), float(target_z)]


def calculate_target_yaw(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.atan2(dy, dx)


def main():
    # Bash
    if len(sys.argv) < 6:
        print("参数错误!")
        print(
            "使用方法: python3 nav_targets_generator.py "
            "<groups_num> <targets_num> <scene_path> <tasks_path> <start_id>"
        )
        sys.exit(1)
    groups_num, targets_num, scene_path, tasks_path, start_id = sys.argv[1:6]

    # Test
    # groups_num, targets_num, start_id = 10, 5, 1
    # # scene_path = "/home/wzq/datasets/InteriorGS_test/InteriorGS_0001_0200/0001_839920"
    # scene_path = "/home/wzq/datasets/InteriorGS/0001_839920"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0085_839946"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0176_840094"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0278_840770"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0406_840148"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0616_841190"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0706_841542"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0716_841552"
    # # scene_path = "/home/wzq/datasets/InteriorGS/0974_841907"
    # tasks_path = "/home/wzq/tasks"

    #
    # 1. Read & Clean Metadata
    #

    groups_num = int(groups_num)
    targets_num = int(targets_num)
    start_id = int(start_id)
    scene_name = os.path.basename(os.path.normpath(scene_path))

    struc_file = os.path.join(scene_path, "structure.json")
    labels_file = os.path.join(scene_path, "labels.json")
    collision_usd_file = os.path.join(scene_path, f"{scene_name}_collision.usd")
    usdz_file = os.path.join(scene_path, f"{scene_name}.usdz")
    usda_file = os.path.join(scene_path, f"{scene_name}.usda")

    tasks_file = os.path.join(tasks_path, "all_task.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")

    if os.path.exists(tasks_path):
        shutil.rmtree(tasks_path)
    os.makedirs(tasks_path)

    if not os.path.exists(struc_file):
        print(f"Not Found {struc_file}!")
        exit(1)

    if not os.path.exists(labels_file):
        print(f"Not Found {labels_file}!")
        exit(1)

    # Read Meta
    with open(struc_file, "r", encoding="utf-8") as file:
        struc_data = json.load(file)
    labels_data = read_labels_data(labels_file)

    # Clean Meta
    cleaned_struc_data = clean_struc_data(struc_data, labels_data)
    cleaned_labels_data = clean_labels_data(labels_data, cleaned_struc_data)

    # Generate Meshes
    meshes, intersector = None, None
    required_files = [collision_usd_file, usdz_file, usda_file]
    files_exist = all(os.path.exists(f) for f in required_files)
    if not files_exist:
        print("生成 Meshes 的文件路径不存在，请检查路径有效性！")
        for name, path in zip(["collision", "usdz", "usda"], required_files):
            print(f"{name}_file: {path}")
        print("将使用场景的 Metadata 生成目标点！")
    else:
        print("正在加载 USD Collision Meshes...")
        meshes = generate_trimesh(usda_file)

        if meshes:
            print("加载 USD Collision Meshes 成功！")
            intersector = trimesh.ray.ray_triangle.RayMeshIntersector(meshes)
        else:
            print("加载 USD Collision Meshes 失败！")
            print("将使用场景的 Metadata 生成目标点！")
    print("-" * 100 + "\n")

    #
    # 2. Generate Targets Paths & Prompts & Floor Plan
    #

    valid_groups_num = 0  # 有效任务组数
    failed_count = 0  # 失败次数统计
    max_attempts = 100  # 最大失败尝试次数
    task_contents = []
    prompts_content = []

    while valid_groups_num < groups_num and failed_count < max_attempts:
        # Targets Path
        print(f"正在生成第 {valid_groups_num + 1}/{groups_num} 组任务...")
        targets_path = generate_targets_path(
            cleaned_labels_data, cleaned_struc_data, targets_num, meshes, intersector
        )

        if len(targets_path) < targets_num + 1:
            failed_count += 1
            print(
                f"× 任务组生成失败, 尝试重新生成！ (失败次数: {failed_count}/{max_attempts})\n"
            )
            continue

        valid_groups_num += 1
        print(
            f"✓ 成功生成第 {valid_groups_num}/{groups_num} 组有效任务！ (目标点数量: {len(targets_path) - 1})\n"
        )

        task_contents.append(targets_path_to_txt(targets_path))

        # Floor Plan
        image_png_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
        image_pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")
        plot_floor_plan(
            cleaned_labels_data,
            cleaned_struc_data,
            targets_path,
            scene_name,
            image_png_path,
            image_pickle_path,
        )

        # Prompts
        prompts_content.append(generate_prompts(start_id, targets_path))
        start_id += 1

    if valid_groups_num < groups_num:
        print(
            f"警告: 只生成 {valid_groups_num}/{groups_num} 个有效任务组！ (最大失败尝试次数: {max_attempts})"
        )

    #
    # 3. Write description files for task groups
    #

    # all_tasks.txt
    tasks_contents = "\n".join(task_contents) + "\n"
    with open(tasks_file, "w", encoding="utf-8") as f:
        f.write(tasks_contents)

    # prompts.txt
    prompts_content = "\n".join(prompts_content) + "\n"
    with open(prompts_file, "w", encoding="utf-8") as f:
        f.write(prompts_content)


if __name__ == "__main__":
    main()
