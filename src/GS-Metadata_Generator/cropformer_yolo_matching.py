#!/usr/bin/env python3

"""
CropFormer Mask + YOLO Open-Vocabulary Integration (Matching & Cropping Pipeline)
Use YOLO's prompt-free open-vocabulary capabilities to assign semantic labels to
CropFormer generated masks via 2D Bounding Box IoU matching, and extract masked RGB sub-images.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")


def setup_yolo_model(model_path: str = "yoloe-26l-seg.pt", categories: List[str] = None):
    """
    Initialize YOLO model and set custom classes for open-vocabulary detection.
    """
    print(f"🚀 Initializing YOLO Open-Vocabulary model...")
    print(f"-model_path: {model_path}")
    model = YOLO(model_path)

    if categories:
        print(f"⚙️ Setting custom detection categories (Prompt-Free Text Queries): {categories}")
        if hasattr(model, 'set_classes'):
            model.set_classes(categories)
        else:
            print(
                "⚠️ Warning: Model does not support 'set_classes'. Make sure you are using an Open-Vocabulary capable model if you want custom text classes.")

    print("✅ YOLO model initialized!\n")
    return model


def yolo_detect(yolo_model, image_path: str, conf: float = 0.25) -> Tuple[np.ndarray, List[str]]:
    """
    Detect objects using YOLO prompt-free mode and extract boxes/labels.
    "unknown" labels are explicitly skipped.
    """
    # 直接进行全图推理 (无需传入 visual_prompts)
    results = yolo_model.predict(image_path, conf=conf, verbose=False)[0]

    boxes_list = []
    labels_list = []

    # 提取检测框 (xyxy 格式), 置信度和类别索引
    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)
    names = results.names  # 类别字典映射

    for box, cls_idx in zip(boxes, classes):
        class_name = names[cls_idx].lower()

        # 直接跳过 unknown 标签
        if class_name == "unknown":
            continue

        boxes_list.append(box)
        labels_list.append(class_name)

    if boxes_list:
        return np.array(boxes_list), labels_list
    else:
        return np.array([]), []


def get_bbox_from_mask(mask: np.ndarray) -> Optional[np.ndarray]:
    """
    根据 CropFormer 生成的二值 Mask 计算 2D BBOX
    返回格式: [x_min, y_min, x_max, y_max]
    """
    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return None  # 空 Mask

    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)

    return np.array([x_min, y_min, x_max, y_max])


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    计算两个 2D BBox 的 IoU (交并比)
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    iou = inter_area / float(box1_area + box2_area - inter_area)
    return iou


def cropformer_yolo_matching_pipeline(
        images_dir: str,
        masks_dir: str,
        output_sub_dir: str,
        yolo_model_path: str,
        categories: List[str],
        conf: float,
        iou_thresh: float
):
    print("🔥 CropFormer + YOLO Open-Vocabulary Matching & Cropping Pipeline\n")

    images_path = Path(images_dir)
    masks_path = Path(masks_dir)
    out_sub_path = Path(output_sub_dir)

    image_files = sorted(list(images_path.glob("*.jpg")))
    if not image_files:
        print(f"[ERROR] 未在 {images_dir} 找到任何 JPG 图片！")
        return

    # 模型初始化
    yolo_model = setup_yolo_model(model_path=yolo_model_path, categories=categories)

    # 统计与映射数据
    global_label_stats = Counter()
    image_mask_mapping = {}

    # 批量处理图片
    print(f"🚀 开始批量处理 {len(image_files)} 张图片...\n")

    for img_file in image_files:
        img_name = img_file.stem
        print(f"[{img_name}]", end=" ", flush=True)

        # 查找该图片对应的 Mask (兼容单文件合并掩码和独立子文件夹掩码)
        cur_in_masks_dir = masks_path / img_name
        merged_mask_file = masks_path / f"{img_name}.png"

        mask_list = []
        if cur_in_masks_dir.is_dir():
            for m_file in sorted(cur_in_masks_dir.glob("*.png")):
                m_img = cv2.imread(str(m_file), cv2.IMREAD_GRAYSCALE)
                if m_img is not None:
                    mask_list.append((m_file.name, m_img))
        elif merged_mask_file.is_file():
            # 读取合并掩码 (包含多个物体的索引)，使用 IMREAD_UNCHANGED 兼容 16 位图
            merged_mask = cv2.imread(str(merged_mask_file), cv2.IMREAD_UNCHANGED)
            if merged_mask is not None:
                unique_ids = np.unique(merged_mask)
                for uid in unique_ids:
                    if uid == 0:  # 背景跳过
                        continue
                    # 将对应索引提取为独立的二值掩码
                    binary_mask = (merged_mask == uid).astype(np.uint8) * 255
                    mask_list.append((f"mask_{uid}.png", binary_mask))
        else:
            print(f" ⚠️ 未找到对应的 Mask 文件夹或文件，跳过！")
            continue

        if not mask_list:
            print(f" ⚠️ Mask 为空，跳过！")
            continue

        # 读取 RGB 原图 (用 cv2 读取，方便后续直接掩码操作，格式为 BGR)
        img_bgr = cv2.imread(str(img_file))
        if img_bgr is None:
            print(f" ⚠️ 无法读取 RGB 图像，跳过！")
            continue

        # 1. YOLO 检测整张 RGB 图像
        yolo_boxes, yolo_labels = yolo_detect(yolo_model, str(img_file), conf=conf)

        if len(yolo_boxes) == 0:
            print(f" 📉 YOLO 未检测到任何有效物体")
            yolo_labels = []

        # 创建该图的输出子目录
        cur_out_masks_dir = out_sub_path / img_name
        cur_out_masks_dir.mkdir(parents=True, exist_ok=True)

        # 2. 读取 Masks，计算 BBox 并与 YOLO 进行 IoU 匹配，最后扣出 RGB
        img_label_stats = Counter()
        mask_label_map = {}

        # 记录当前图片下各个标签出现的次数 (用于生成 _0, _1 的 instance_idx)
        instance_counter = defaultdict(int)

        # 新增一个专门用于保存文件的连续编号计数器
        saved_mask_idx = 0

        for mask_idx, (mask_name_orig, mask_gray) in enumerate(mask_list):
            # 提取 Mask 的 2D BBox
            mask_box = get_bbox_from_mask(mask_gray)
            if mask_box is None:
                continue

            best_iou = 0.0
            best_label = "unknown"

            # 与所有 YOLO 检测框计算 IoU，寻找最匹配的标签
            for y_box, y_label in zip(yolo_boxes, yolo_labels):
                iou = compute_iou(mask_box, y_box)
                if iou > best_iou:
                    best_iou = iou
                    best_label = y_label

            # 如果最高 IoU 达到阈值，则分配标签，否则保持 unknown
            final_label = best_label if best_iou >= iou_thresh else "unknown"

            # 【需求处理】对于没有匹配上任何物体，或者被判为 unknown 的 Mask，直接跳过不保存
            if final_label == "unknown":
                continue

            # --- 开始抠图与保存操作 ---

            # 格式化标签名称 (替换空格为下划线，例如 "office chair" -> "office_chair")
            safe_label = final_label.replace(" ", "_")

            # 获取该标签在该图中的实例索引
            instance_idx = instance_counter[safe_label]
            instance_counter[safe_label] += 1

            # 构造新的文件名，使用 saved_mask_idx 替代原先的 mask_idx
            new_mask_name = f"{saved_mask_idx}_{safe_label}_{instance_idx}_mask.png"
            new_masked_img_name = f"{saved_mask_idx}_{safe_label}_{instance_idx}_masked.jpg"

            # 成功分配编号后，计数器 +1
            saved_mask_idx += 1

            # 扣出带掩码的 RGB 图 (背景置黑)
            masked_bgr = img_bgr.copy()
            mask_bool = mask_gray > 0
            masked_bgr[~mask_bool] = 0

            # 保存 Mask 和 抠图
            cv2.imwrite(str(cur_out_masks_dir / new_mask_name), mask_gray)
            cv2.imwrite(str(cur_out_masks_dir / new_masked_img_name), masked_bgr)

            # 记录数据用于最终统计
            mask_label_map[new_mask_name] = final_label
            img_label_stats[final_label] += 1
            global_label_stats[final_label] += 1

        image_mask_mapping[img_name] = mask_label_map
        print(f" 获取 {sum(img_label_stats.values())} 个物体")

    # 3. 汇总输出
    print("\n" + "=" * 50)
    print("📊 最终全局标签统计结果 (Global Mask Label Stats):")
    print("=" * 50)
    for label, count in global_label_stats.most_common():
        print(f"  - 类别: {label:<20} | Mask 数量: {count}")
    print("=" * 50)

    print(f"\n📁 Sub Masks 和 Sub RGB 文件已保存至: {out_sub_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="CropFormer Mask & YOLO Open-Vocab Matching & Cropping Pipeline")
    parser.add_argument("--images-dir", type=str, required=True, help="Input RGB images directory")
    parser.add_argument("--masks-dir", type=str, required=True, help="Input CropFormer original masks directory")
    parser.add_argument("--categories", nargs="+", default=None, help="Specific text prompts for Open-Vocabulary detection (e.g., person car table).")
    parser.add_argument("--output-sub-dir", type=str, required=True, help="Directory to save the renamed sub masks and masked RGB images")
    parser.add_argument("--yolo-model", type=str, default="yoloe-26l-seg.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="IoU threshold for assigning YOLO label to Mask")
    args = parser.parse_args()

    # Launch
    cropformer_yolo_matching_pipeline(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        output_sub_dir=args.output_sub_dir,
        yolo_model_path=args.yolo_model,
        categories=args.categories,
        conf=args.conf,
        iou_thresh=args.iou_thresh
    )


if __name__ == "__main__":
    main()
