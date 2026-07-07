#!/usr/bin/env python3

import copy
import json
import numpy as np

from utils.bbox_utils import get_bbox_coords


def read_labels_data(labels_json):
    """读取 labels.json, 返回 {label: [{ins_id, bbox}, ...]}.

    label 会做标准化处理: 小写、下划线→空格。
    """

    with open(labels_json, "r", encoding="utf-8") as file:
        labels = json.load(file)

    label_data = {}
    for item in labels:
        if "label" in item and "bounding_box" in item:
            label = item["label"]
            label = str(label).strip().lower()  # 去除多余空格，统一小写
            label = label.replace("_", " ").replace("  ", " ")  # 替换下划线和多余空格为单个空格

            ins_id = item.get("ins_id", "N/A")
            bbox = item["bounding_box"]

            if label not in label_data:  # Necessary!
                label_data[label] = []

            label_data[label].append({"ins_id": ins_id, "bbox": bbox})

    return label_data


def clean_labels_data(
    labels_data,
    volume_thr=(0.1, 20),
    flat_thr=0.1,
    height_thr=(0.2, 2.0),
    cover_thr=0.75,
    banned_labels=("house",),
):
    """基于标签规则过滤与去重.

    1. 剔除不符合体积/扁平度/高度阈值的 item, 以及 banned_labels 中的 label。
    2. 消除 2D 重叠面积过大的 item (保留面积更大者)。

    Args:
        labels_data:   {label: [{ins_id, bbox}, ...]}
        volume_thr:    (min, max) 体积阈值 (m³)
        flat_thr:      最小边长阈值 (m)
        height_thr:    (min, max) 平均高度阈值 (m)
        cover_thr:     重叠面积比例阈值 (0~1)
        banned_labels: 禁止出现的标签集合

    Returns:
        清洗后的 labels_data (同格式)。
    """

    cleaned_labels_data = copy.deepcopy(labels_data)

    #
    # 1、剔除无效 items
    #

    for label, items in list(cleaned_labels_data.items()):
        valid_items = []
        for item in items:
            bbox = item["bbox"]

            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            size_z = max(z_coords) - min(z_coords)

            volume = size_x * size_y * size_z
            mean_z = np.mean(z_coords)

            if volume < volume_thr[0] or volume > volume_thr[1]:  # 体积
                continue

            if size_x < flat_thr or size_y < flat_thr or size_z < flat_thr:  # 扁平度
                continue

            if mean_z < height_thr[0] or mean_z > height_thr[1]:  # 高度
                continue

            if label in banned_labels:  # 禁止出现
                continue

            valid_items.append(item)

        if valid_items:
            cleaned_labels_data[label] = valid_items
        else:
            del cleaned_labels_data[label]

    #
    # 2、消除重叠面积过大 items
    #

    # 将所有 items 铺开，并按照 area 从大到小排序
    sorted_items = []
    for label, items in cleaned_labels_data.items():
        for item in items:
            bbox = item["bbox"]
            x_coords, y_coords, z_coords = get_bbox_coords(bbox)
            size_x = max(x_coords) - min(x_coords)
            size_y = max(y_coords) - min(y_coords)
            area = size_x * size_y
            sorted_items.append({"label": label, "item": item, "area": area})
    sorted_items.sort(key=lambda x: x["area"], reverse=True)

    def compute_max_cover_ratio(bbox1, bbox2):
        xs1, ys1, zs1 = get_bbox_coords(bbox1)
        x1_min, x1_max = min(xs1), max(xs1)
        y1_min, y1_max = min(ys1), max(ys1)

        xs2, ys2, zs2 = get_bbox_coords(bbox2)
        x2_min, x2_max = min(xs2), max(xs2)
        y2_min, y2_max = min(ys2), max(ys2)

        inter_x1 = max(x1_min, x2_min)
        inter_y1 = max(y1_min, y2_min)
        inter_x2 = min(x1_max, x2_max)
        inter_y2 = min(y1_max, y2_max)

        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)

        ratio1 = inter_area / area1 if area1 > 0 else 0.0
        ratio2 = inter_area / area2 if area2 > 0 else 0.0
        return max(ratio1, ratio2)

    kept_items = []
    for cur_item in sorted_items:
        cur_bbox = cur_item["item"]["bbox"]
        cur_area = cur_item["area"]

        should_add = True
        indices_to_remove = []

        for i, kept_item in enumerate(kept_items):
            kept_bbox = kept_item["item"]["bbox"]
            kept_area = kept_item["area"]

            max_cover_ratio = compute_max_cover_ratio(kept_bbox, cur_bbox)

            if max_cover_ratio > cover_thr:
                if cur_area > kept_area:
                    indices_to_remove.append(i)
                else:
                    should_add = False
                    break

        if should_add:
            for i in sorted(indices_to_remove, reverse=True):
                kept_items.pop(i)
            kept_items.append(cur_item)

    kept_items.sort(key=lambda x: x["area"], reverse=True)

    cleaned_labels_data = {}
    for item in kept_items:
        label = item["label"]
        if label not in cleaned_labels_data:
            cleaned_labels_data[label] = []
        cleaned_labels_data[label].append(item["item"])

    return cleaned_labels_data
