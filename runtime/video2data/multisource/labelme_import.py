"""Import native Labelme polygons without generating captions or training approval.

Coordinates remain continuous native-image pixels, inclusive of the image edge:
0 <= x <= width, 0 <= y <= height. Nothing is resized, clipped, or inferred.
"""
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageDraw

from video2data.common.storage.local import local_path, safe_child, sha256
from video2data.multisource.operators import json_once, write_once

MAX_ANNOTATION_BYTES = 32 * 1024 * 1024
OPERATOR_VERSION = "0.1.0"


def _pair_key(record):
    value = record.get("source_metadata", {}).get("pair_key", record.get("pair_key"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("labelme_pair_key_required")
    return value


def _paired_annotation(item, assets):
    key = _pair_key(item)
    matches = [asset for asset in assets if asset.get("role") == "annotation"
               and asset.get("source_metadata", {}).get("pair_key", asset.get("pair_key")) == key]
    if len(matches) != 1:
        raise ValueError("labelme_annotation_missing" if not matches else "labelme_annotation_ambiguous")
    asset = matches[0]
    imeta, ameta = item.get("source_metadata", {}), asset.get("source_metadata", {})
    for name in ("dataset", "source_version"):
        left, right = imeta.get(name), ameta.get(name, asset.get(name))
        if left is not None and right is not None and left != right:
            raise ValueError("labelme_pair_dataset_or_version_mismatch")
    source = urlsplit(str(asset["source_uri"]))
    unresolved = Path(unquote(source.path) if source.scheme else asset["source_uri"]).expanduser()
    if unresolved.is_symlink():
        raise ValueError("labelme_annotation_unsafe_or_too_large")
    path = local_path(asset["source_uri"])
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_ANNOTATION_BYTES:
        raise ValueError("labelme_annotation_unsafe_or_too_large")
    payload = path.read_bytes()
    if len(payload) > MAX_ANNOTATION_BYTES or hashlib.sha256(payload).hexdigest() != asset["sha256"]:
        raise ValueError("labelme_annotation_hash_mismatch")
    return asset, payload


def _polygons(document, width, height):
    if not isinstance(document, dict):
        raise ValueError("labelme_annotation_must_be_object")
    shapes = document.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError("labelme_shapes_empty_or_invalid")
    polygons = []
    for index, shape in enumerate(shapes):
        if not isinstance(shape, dict) or shape.get("shape_type", "polygon") != "polygon":
            raise ValueError("labelme_shape_type_not_polygon")
        label = shape.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("labelme_category_label_required")
        raw_points = shape.get("points")
        if not isinstance(raw_points, list) or len(raw_points) < 3:
            raise ValueError("labelme_polygon_requires_three_vertices")
        points = []
        for point in raw_points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("labelme_polygon_point_requires_xy")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point):
                raise ValueError("labelme_polygon_coordinate_not_finite_number")
            try:
                x, y = map(float, point)
            except (ValueError, OverflowError) as error:
                raise ValueError("labelme_polygon_coordinate_not_finite_number") from error
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("labelme_polygon_coordinate_not_finite_number")
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError("labelme_polygon_outside_native_image")
            points.append([x, y])
        if len({tuple(p) for p in points}) < 3:
            raise ValueError("labelme_polygon_requires_three_distinct_vertices")
        area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2
        if area <= 0:
            raise ValueError("labelme_polygon_degenerate")
        group = shape.get("group_id")
        if group is not None and (isinstance(group, bool) or not isinstance(group, (int, str))):
            raise ValueError("labelme_group_id_invalid")
        polygons.append({"source_shape_index": index, "category": label, "shape_type": "polygon",
                         "points": points, "group_id": group, "area_native_pixels_squared": area})
    return polygons


def _import_one(item, assets, output):
    asset, payload = _paired_annotation(item, assets)
    folder = safe_child(Path(output), item["sample_id"])
    folder.mkdir(parents=True, exist_ok=True)
    raw_path = safe_child(folder, "labelme_source.json")
    write_once(raw_path, payload)
    media_prefix = "media/" + item["sample_id"] + "/"
    item["labelme_info"] = {"source_annotation_asset_id": asset["asset_id"],
                            "source_annotation_sha256": asset["sha256"], "pair_key": _pair_key(item),
                            "raw_annotation": media_prefix + raw_path.name,
                            "raw_annotation_bytes_preserved": True}
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("labelme_annotation_json_invalid") from error
    if not isinstance(document, dict):
        raise ValueError("labelme_annotation_must_be_object")
    source_basename = Path(item["file_path"]).name
    image_path = document.get("imagePath")
    if not isinstance(image_path, str) or not image_path:
        raise ValueError("labelme_image_path_required")
    # The annotation path is a string to verify, never a path to dereference.
    if PurePosixPath(image_path.replace("\\", "/")).name != source_basename:
        raise ValueError("labelme_image_basename_mismatch")
    info = item.get("native_image_info", item.get("image_info", {}))
    width, height = info.get("width"), info.get("height")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError("labelme_native_image_dimensions_required")
    if document.get("imageWidth") != width or document.get("imageHeight") != height:
        raise ValueError("labelme_annotation_dimensions_mismatch")
    native_path = safe_child(folder, "image.png")
    if not native_path.is_file():
        raise ValueError("labelme_native_png_required")
    native_sha = sha256(native_path)
    with Image.open(native_path) as original:
        original.load()
        if original.size != (width, height):
            raise ValueError("labelme_native_png_dimensions_mismatch")
        native = original.convert("RGBA")
    polygons = _polygons(document, width, height)
    normalized = {"schema_version": "labelme_native_polygons.v1", "coordinate_schema": "coordinate_native_pixels",
                  "bounds_convention": "continuous native image edges: 0<=x<=width, 0<=y<=height",
                  "image_width": width, "image_height": height, "source_image_basename": source_basename,
                  "source_image_asset_id": item["source_asset_id"], "native_png_sha256": native_sha,
                  "source_annotation_asset_id": asset["asset_id"], "source_annotation_sha256": asset["sha256"],
                  "pair_key": _pair_key(item), "polygons": polygons, "caption_generated": False,
                  "text_caption": "not_provided", "action_labels": "not_provided",
                  "rights_status": "needs_review", "training_eligible": False}
    json_once(folder / "normalized_polygons.json", normalized)
    canvas = Image.new("RGBA", native.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    colors = [(239, 83, 80), (66, 165, 245), (102, 187, 106), (255, 167, 38), (171, 71, 188)]
    for polygon in polygons:
        color = colors[int(hashlib.sha256(polygon["category"].encode()).hexdigest()[:8], 16) % len(colors)]
        points = [tuple(p) for p in polygon["points"]]
        draw.polygon(points, fill=color + (56,))
        draw.line(points + points[:1], fill=color + (255,), width=2)
    overlay = io.BytesIO()
    Image.alpha_composite(native, canvas).convert("RGB").save(overlay, format="PNG")
    write_once(folder / "labelme_overlay_qa.png", overlay.getvalue())
    if sha256(native_path) != native_sha:
        raise ValueError("labelme_native_png_changed_during_import")
    item["labelme_info"].update(status="source_imported", coordinate_schema="coordinate_native_pixels",
                               normalized_polygons=media_prefix + "normalized_polygons.json",
                               qa_overlay=media_prefix + "labelme_overlay_qa.png", polygon_count=len(polygons),
                               native_image_preserved=True, native_png_sha256=native_sha,
                               rights_status="needs_review", training_eligible=False)
    item["annotation_status"] = "source_imported"
    item["annotation_info"] = {"status": "source_imported", "operator": "labelme_source_import",
                               "operator_version": OPERATOR_VERSION, "coordinate_schema": "coordinate_native_pixels",
                               "source_annotation_asset_id": asset["asset_id"], "polygon_count": len(polygons),
                               "category_labels": sorted({p["category"] for p in polygons}),
                               "category_labels_are_caption": False, "caption_generated": False,
                               "text_caption": "not_provided", "vlm_called": False, "action_labels": "not_provided",
                               "business_annotation": "not_run", "rights_status": "needs_review"}
    item["modalities"] = sorted(set(item.get("modalities", [])) | {"polygon_annotation"})
    return item


def import_labelme(items, assets, output):
    """Keep readable images usable for review even if their annotation is invalid."""
    results = []
    for original in items:
        item = dict(original)
        item["training_eligible"] = False
        item["rights_status"] = "needs_review"
        item["usage_eligibility"] = {**item.get("usage_eligibility", {}), "annotation": "blocked"}
        if not item.get("is_valid", False):
            item["labelme_info"] = {"status": "not_run", "reason": "source_image_not_valid"}
            results.append(item)
            continue
        try:
            item = _import_one(item, assets, output)
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError) as error:
            reason = str(error) if isinstance(error, ValueError) and str(error).startswith("labelme_") else "labelme_source_annotation_unreadable"
            item["labelme_info"] = {**item.get("labelme_info", {}), "status": "needs_review", "reason": reason}
            item["annotation_status"] = "needs_review"
            item["annotation_info"] = {"status": "needs_review", "operator": "labelme_source_import",
                                       "operator_version": OPERATOR_VERSION, "reason": reason,
                                       "coordinate_schema": "coordinate_native_pixels", "caption_generated": False,
                                       "vlm_called": False, "action_labels": "not_provided"}
        results.append(item)
    return results
