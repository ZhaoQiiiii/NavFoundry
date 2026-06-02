#!/usr/bin/env python3

"""
YOLO + SAM Integration (Batch Processing Mode)
Combine YOLO's fast detection capabilities with SAM 2's precise zero-shot segmentation.
"""

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    raise ImportError("Please install SAM 2: https://github.com/facebookresearch/sam2")


def setup_yolo_model(model_path: str = "yolo26m.pt"):
    """
    Initialize YOLO model
    """
    print(f"🚀 Initializing YOLO model...")
    print(f"-model_path: {model_path}")
    model = YOLO(model_path)
    print("YOLO model initialized!\n")
    return model


def setup_sam2_model(
        sam2_checkpoint: str, model_cfg: str = "sam2_hiera_large.yaml", device: str = "cuda"
):
    print(f"🚀 Initializing SAM 2 model...")
    print(f"-model_cfg: {model_cfg}")
    print(f"-sam2_checkpoint: {sam2_checkpoint}")
    if not os.path.exists(sam2_checkpoint):
        raise FileNotFoundError(f"SAM 2 checkpoint not found: {sam2_checkpoint}")

    # Build SAM 2 and Predictor
    sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device)
    predictor = SAM2ImagePredictor(sam2_model)
    print("SAM2 model initialized!\n")
    return predictor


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


def sam2_segment(
        sam2_predictor, image: np.ndarray, boxes: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate masks using SAM 2 with batch box prompts.
    SAM 2 is capable of taking multiple boxes at once for faster inference.
    """
    # Set image for SAM 2
    sam2_predictor.set_image(image)

    # SAM 2 可以直接接受形状为 (N, 4) 的 numpy 数组进行批量预测
    masks, scores, _ = sam2_predictor.predict(
        box=boxes,
        multimask_output=False  # 取最好的一层 mask
    )

    # masks 形状为 (N, 1, H, W)，我们将其压缩为 (N, H, W)
    if len(masks.shape) == 4:
        masks = np.squeeze(masks, axis=1)

    return masks, scores


def visualize_results(
        image: Image.Image,
        boxes: np.ndarray,
        labels: List[str],
        masks: np.ndarray = None,
        save_path: str = "output_visualization.jpg",
):
    """
    Visualize YOLO detection and SAM 2 segmentation results
    """

    fig, axes = plt.subplots(1, 2 if masks is not None else 1, figsize=(20, 10))
    if masks is None:
        axes = [axes]

    img_array = np.array(image)
    colors = plt.cm.hsv(np.linspace(0, 1, len(boxes))).tolist()

    # ====== 左侧：YOLO 目标检测结果 ======
    yolo_vis_img = image.copy()
    draw_yolo = ImageDraw.Draw(yolo_vis_img)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)

    for box, label, color in zip(boxes, labels, colors):
        color_rgb = tuple((np.array(color[:3]) * 255).astype(int))
        x1, y1, x2, y2 = box
        draw_yolo.rectangle([x1, y1, x2, y2], outline=color_rgb, width=4)
        bbox = draw_yolo.textbbox((x1, y1 - 25), label, font=font)
        draw_yolo.rectangle(bbox, fill=color_rgb)
        draw_yolo.text((x1, y1 - 25), label, fill=(255, 255, 255), font=font)

    axes[0].imshow(yolo_vis_img)
    axes[0].set_title("YOLO Detection (Bounding Boxes)", fontsize=16)
    axes[0].axis("off")

    # ====== 右侧：SAM 2 分割结果 ======
    if masks is not None:
        mask_overlay = np.zeros_like(img_array, dtype=np.float32)

        for mask, color in zip(masks, colors):
            color_rgb = np.array(color[:3]) * 255
            # 将 mask 应用到叠加层上
            for c in range(3):
                mask_overlay[:, :, c] = np.where(mask, color_rgb[c], mask_overlay[:, :, c])

        # 混合原图与掩码
        alpha = 0.5
        mask_indices = np.any(masks, axis=0)  # 找出所有有 mask 的区域
        blended = img_array.copy().astype(np.float32)
        blended[mask_indices] = blended[mask_indices] * (1 - alpha) + mask_overlay[mask_indices] * alpha
        blended_pil = Image.fromarray(blended.astype(np.uint8))

        draw_sam = ImageDraw.Draw(blended_pil)
        for box, label, color in zip(boxes, labels, colors):
            color_rgb = tuple((np.array(color[:3]) * 255).astype(int))
            x1, y1, x2, y2 = box
            draw_sam.rectangle([x1, y1, x2, y2], outline=color_rgb, width=3)
            bbox = draw_sam.textbbox((x1, y1 - 25), label, font=font)
            draw_sam.rectangle(bbox, fill=color_rgb)
            draw_sam.text((x1, y1 - 25), label, fill=(255, 255, 255), font=font)

        axes[1].imshow(blended_pil)
        axes[1].set_title("SAM2 Segmentation (Masks + Boxes)", fontsize=16)
        axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_individual_masks(
        image: Image.Image,
        masks: np.ndarray,
        labels: List[str],
        output_dir: str = "output_masks",
):
    """
    Save individual masks and masked images
    """
    os.makedirs(output_dir, exist_ok=True)
    img_array = np.array(image)

    for idx, (mask, label) in enumerate(zip(masks, labels)):
        masked_img = img_array.copy()

        mask_bool = mask > 0 if mask.dtype != bool else mask
        masked_img[~mask_bool] = 0

        safe_label = label.replace(" ", "_")

        mask_path = os.path.join(output_dir, f"{idx}_{safe_label}_mask.png")
        cv2.imwrite(mask_path, (mask_bool * 255).astype(np.uint8))

        masked_path = os.path.join(output_dir, f"{idx}_{safe_label}_masked.jpg")
        cv2.imwrite(masked_path, cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR))


def yolo_sam2_batch_pipeline(
        images_dir: str,
        categories: List[str],
        yolo_model_path: str,
        sam2_checkpoint: str,
        sam2_config: str,
        vis_dir: str,
        masks_dir: str,
        merged_masks_dir: str,
        save_individual: bool,
        conf: float
):
    print("🔥 YOLO + SAM2 Integration Pipeline (Batch Mode)\n")

    images_path = Path(images_dir)
    image_files = sorted(list(images_path.glob("*.jpg")))
    if not image_files:
        print(f"[ERROR] 未在 {images_dir} 找到任何 JPG 图片！")
        return

    # 模型初始化
    yolo_model = setup_yolo_model(model_path=yolo_model_path)
    sam2_predictor = setup_sam2_model(sam2_checkpoint=sam2_checkpoint, model_cfg=sam2_config)

    # 批量处理图片
    print(f"\n🚀 开始批量处理 {len(image_files)} 张图片...\n")

    for img_file in image_files:
        img_name = img_file.stem

        cur_vis_file = Path(vis_dir) / f"{img_name}_vis.jpg"
        cur_mask_dir = Path(masks_dir) / img_name
        cur_merged_file = Path(merged_masks_dir) / f"{img_name}.png"

        if cur_vis_file.exists() and cur_merged_file.exists():
            print(f"[{img_name}]  图片已处理，跳过！")
            continue

        print(f"[{img_name}]", end=" ", flush=True)

        image = Image.open(img_file).convert("RGB")
        img_array = np.array(image)
        height, width = img_array.shape[:2]

        # 1. YOLO 检测
        boxes, labels = yolo_detect(yolo_model, image, categories, conf=conf)
        if len(boxes) == 0:
            print(" 未检测到物体，保存为全黑掩码")
            image.save(cur_vis_file)

            # 内存中直接生成全黑掩码并保存
            black_canvas = np.zeros((height, width), dtype=np.uint8)
            Image.fromarray(black_canvas, mode='L').save(cur_merged_file)

            if save_individual:
                cur_mask_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(black_canvas, mode='L').save(cur_mask_dir / "0_background_mask.png")
            continue

        # 2. SAM2 分割
        masks, scores = sam2_segment(sam2_predictor, img_array, boxes)

        # 3. 保存可视化图片
        visualize_results(image, boxes, labels, masks, save_path=str(cur_vis_file))

        # 4. 保存 & 合并 Sub-Masks
        if save_individual:
            save_individual_masks(image, masks, labels, output_dir=str(cur_mask_dir))

        canvas = np.zeros((height, width), dtype=np.uint16)
        for i, mask in enumerate(masks, start=1):
            mask_bool = mask > 0 if mask.dtype != bool else mask
            canvas[mask_bool] = i  # 像素赋值

        cv2.imwrite(str(cur_merged_file), canvas)
        unique_ids = len(np.unique(canvas)) - 1

        print(f" 找到 {len(boxes)} 个物体 -> 已合并 {unique_ids} 个实例")


def main():
    parser = argparse.ArgumentParser(description="YOLO & SAM2 Batch Processing")

    # 输入配置
    parser.add_argument("--images-dir", type=str, required=True, help="Input images directory")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="Specific categories to detect (e.g., person car). If empty, detects all.")

    parser.add_argument("--yolo-model", type=str, default="yolo26m.pt", help="YOLO model path")
    parser.add_argument("--sam2-checkpoint", type=str, default="sam2_hiera_large.pt", help="SAM 2 checkpoint path")
    parser.add_argument("--sam2-config", type=str, default="sam2_hiera_l.yaml", help="SAM 2 config file")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")

    # 输出配置
    parser.add_argument("--vis-dir", type=str, required=True, help="Output visualization directory")
    parser.add_argument("--masks-dir", type=str, required=True, help="Directory for individual sub-masks")
    parser.add_argument("--merged-masks-dir", type=str, required=True, help="Directory for merged masks")
    parser.add_argument("--no-individual", action="store_true", help="Don't save individual masks")

    args = parser.parse_args()
    Path(args.vis_dir).mkdir(parents=True, exist_ok=True)
    Path(args.masks_dir).mkdir(parents=True, exist_ok=True)
    Path(args.merged_masks_dir).mkdir(parents=True, exist_ok=True)

    # Launch!
    yolo_sam2_batch_pipeline(
        images_dir=args.images_dir,
        categories=args.categories,
        yolo_model_path=args.yolo_model,
        sam2_checkpoint=args.sam2_checkpoint,
        sam2_config=args.sam2_config,
        vis_dir=args.vis_dir,
        masks_dir=args.masks_dir,
        merged_masks_dir=args.merged_masks_dir,
        save_individual=not args.no_individual,
        conf=args.conf
    )


if __name__ == "__main__":
    main()
