#!/usr/bin/env python3

"""
YOLO Label Collection (Batch Processing Mode)
Use YOLO's fast detection capabilities to collect unique labels for EACH image.
Outputs a JSON mapping file for downstream models (like Rex-Omni) to query.
"""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")


def setup_yolo_model(model_path: str = "yolo26m.pt"):
    """
    Initialize YOLO model
    """
    print(f"🚀 Initializing YOLO model...")
    print(f"-model_path: {model_path}")
    model = YOLO(model_path)
    print("YOLO model initialized!\n")
    return model


def yolo_detect(
        yolo_model, image: Image.Image, categories: List[str] = None, conf: float = 0.25
) -> Tuple[np.ndarray, List[str]]:
    """
    Detect objects using YOLO and extract boxes, filtering by categories if specified.
    """

    # YOLO 默认接受 PIL Image 或 NumPy array
    results = yolo_model(image, conf=conf, verbose=False)[0]

    boxes_list = []
    labels_list = []

    # 提取检测框 (xyxy 格式), 置信度和类别索引
    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)
    names = results.names  # 类别字典映射

    for box, cls_idx in zip(boxes, classes):
        class_name = names[cls_idx]

        # 如果指定了 categories，则只保留指定的类别；如果没有指定，则保留所有
        if not categories or class_name in categories:
            boxes_list.append(box)
            labels_list.append(class_name)

    if boxes_list:
        return np.array(boxes_list), labels_list
    else:
        return np.array([]), []


def yolo_collect_labels_pipeline(
        images_dir: str,
        categories: List[str],
        yolo_model_path: str,
        output_json: str,
        conf: float
):
    print("🔥 YOLO Label Collection Pipeline (Image-Specific Mode)\n")

    images_path = Path(images_dir)
    image_files = sorted(list(images_path.glob("*.jpg")))
    if not image_files:
        print(f"[ERROR] 未在 {images_dir} 找到任何 JPG 图片！")
        return

    # 模型初始化
    yolo_model = setup_yolo_model(model_path=yolo_model_path)

    # 用于保存 图片名 -> 标签列表 的映射字典
    image_labels_map = {}
    total_labels_found = set() # 仅用于统计总共有多少种唯一标签

    # 批量处理图片
    print(f"\n🚀 开始批量处理 {len(image_files)} 张图片...\n")

    for img_file in image_files:
        img_name = img_file.stem

        print(f"[{img_name}]", end=" ", flush=True)

        image = Image.open(img_file).convert("RGB")

        # 1. YOLO 检测
        boxes, labels = yolo_detect(yolo_model, image, categories, conf=conf)

        if len(boxes) == 0:
            print(" 未检测到物体")
            image_labels_map[img_name] = [] # 记录为空列表
            continue

        # 2. 收集并记录当前图片的去重 Labels
        current_image_labels = sorted(list(set(labels)))
        image_labels_map[img_name] = current_image_labels
        
        # 统计整体进度
        total_labels_found.update(current_image_labels)

        print(f" 找到 {len(boxes)} 个物体 -> 包含标签: {current_image_labels}")

    # 3. 将字典写入 JSON 文件
    print(f"\n✅ 处理完成！全部图片中共出现过 {len(total_labels_found)} 种不同的标签。")

    output_path = Path(output_json)
    # 确保输出文件所在的目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        # 使用 indent=4 格式化 JSON，使其具备良好的可读性
        json.dump(image_labels_map, f, indent=4, ensure_ascii=False)

    print(f"📄 图片标签映射表已保存至: {output_path.resolve()}\n")


def main():
    parser = argparse.ArgumentParser(description="YOLO Label Collection (Image-Specific)")

    # 输入配置
    parser.add_argument("--images-dir", type=str, required=True, help="Input images directory")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Specific categories to detect (e.g., person car). If empty, detects all.")
    parser.add_argument("--yolo-model", type=str, default="yolo26m.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")

    # 输出配置
    parser.add_argument("--output-json", type=str, default="image_labels_map.json", help="Output JSON file path for labels mapping")

    args = parser.parse_args()

    # Launch!
    yolo_collect_labels_pipeline(
        images_dir=args.images_dir,
        categories=args.categories,
        yolo_model_path=args.yolo_model,
        output_json=args.output_json,
        conf=args.conf
    )


if __name__ == "__main__":
    main()