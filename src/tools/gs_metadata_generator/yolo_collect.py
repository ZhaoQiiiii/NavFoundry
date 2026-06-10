#!/usr/bin/env python3

"""
YOLO Label Collection (Batch Processing Mode)
Use YOLO's fast detection capabilities to collect unique labels across images.
"""

import argparse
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
        output_txt: str,
        conf: float
):
    print("🔥 YOLO Label Collection Pipeline (Batch Mode)\n")

    images_path = Path(images_dir)
    image_files = sorted(list(images_path.glob("*.jpg")))
    if not image_files:
        print(f"[ERROR] 未在 {images_dir} 找到任何 JPG 图片！")
        return

    # 模型初始化
    yolo_model = setup_yolo_model(model_path=yolo_model_path)

    # 用于汇总所有图片去重后的标签
    all_unique_labels = set()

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
            continue

        # 2. 收集并记录当前图片的 Labels
        current_image_labels = set(labels)
        all_unique_labels.update(current_image_labels)

        print(f" 找到 {len(boxes)} 个物体 -> 包含的标签: {list(current_image_labels)}")

    # 3. 汇总并写入文本文件
    print(f"\n✅ 处理完成！共发现 {len(all_unique_labels)} 种不同的标签。")

    output_path = Path(output_txt)
    # 确保输出文件所在的目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for label in sorted(list(all_unique_labels)):
            f.write(f"{label}\n")

    print(f"📄 所有标签已汇总并保存至: {output_path.resolve()}\n")


def main():
    parser = argparse.ArgumentParser(description="YOLO Label Collection (Batch Processing)")

    # 输入配置
    parser.add_argument("--images-dir", type=str, required=True, help="Input images directory")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Specific categories to detect (e.g., person car). If empty, detects all.")
    parser.add_argument("--yolo-model", type=str, default="yolo26m.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")

    # 输出配置
    parser.add_argument("--output-txt", type=str, default="collected_labels.txt", help="Output text file path for labels")

    args = parser.parse_args()

    # Launch!
    yolo_collect_labels_pipeline(
        images_dir=args.images_dir,
        categories=args.categories,
        yolo_model_path=args.yolo_model,
        output_txt=args.output_txt,
        conf=args.conf
    )


if __name__ == "__main__":
    main()
