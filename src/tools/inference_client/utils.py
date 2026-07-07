#!/usr/bin/env python3

import base64
import json
import re
from io import BytesIO

from PIL import Image  # type: ignore


def image_to_base64(image_path: str):
    """将本地图片编码为 (base64 字符串, mime, PIL.Image)。

    RGBA/P 模式转 RGB 存为 JPEG,其余存为 PNG。返回的 PIL 对象便于调用方
    获取尺寸或后续绘制,与参考实现保持一致。
    """
    img = Image.open(image_path)
    buf = BytesIO()
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    fmt = "JPEG" if img.mode == "RGB" else "PNG"
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return b64, mime, img


def to_image_url(img: str) -> str:
    """把一项图像输入(路径 / 链接 / data URL)规整为 image_url 的 url 字段。"""
    if img.startswith(("http://", "https://", "data:")):
        return img
    b64, mime, _ = image_to_base64(img)
    return f"data:{mime};base64,{b64}"


def build_vision_content(prompt: str, images):
    """构造多模态 message 的 content 列表(图像在前,文本在后)。

    images: 可迭代,每项是本地文件路径、http(s) 链接或已编码的 data URL。
    """
    content = []
    for img in images:
        content.append({"type": "image_url", "image_url": {"url": to_image_url(img)}})
    content.append({"type": "text", "text": prompt})
    return content


def extract_json(text: str):
    """从模型返回文本中提取 JSON 对象(可能包裹在 markdown 代码块中)。

    解析失败返回 None。移植自参考实现 TEST_VLM_EXPL_1.0/scripts/vllm_call.py。
    """
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    json_str = m.group(1).strip() if m else text.strip()

    m2 = re.search(r"\{[\s\S]*\}", json_str)
    if m2:
        json_str = m2.group(0)

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None
