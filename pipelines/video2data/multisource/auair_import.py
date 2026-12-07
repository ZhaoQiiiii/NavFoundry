"""Import native AU-AIR frame/state/box correspondence without inventing actions.

AU-AIR legacy annotation fields include nonstandard spelling and ambiguous units.
Their exact values and source row remain preserved; no clock/axis/unit assumption
is silently used to manufacture action supervision.
"""
import json
import hashlib
import math
from collections import defaultdict
from pathlib import Path

from video2data.common.storage.local import atomic_json, local_path


STATE_KEYS = ("platform", "time", "longtitude", "latitude", "altitude",
              "linear_x", "linear_y", "linear_z", "angle_phi", "angle_theta", "angle_psi")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def import_auair(items, assets, output):
    sources = [a for a in assets if a["role"] == "state_annotation" or
               (a["role"] == "annotation" and a.get("source_metadata", {}).get("source_format") == "auair_native_annotation")]
    if len(sources) != 1:
        raise ValueError("auair_requires_one_official_state_annotation_asset")
    source = sources[0]
    annotation_path = local_path(source["source_uri"])
    if annotation_path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("auair_annotation_exceeds_64mb_limit")
    annotation_bytes = annotation_path.read_bytes()
    if len(annotation_bytes) > 64 * 1024 * 1024:
        raise ValueError("auair_annotation_exceeds_64mb_limit")
    if hashlib.sha256(annotation_bytes).hexdigest() != source["sha256"]:
        raise ValueError("auair_annotation_changed_after_registration")
    raw = json.loads(annotation_bytes)
    categories = raw.get("categories", [])
    if not isinstance(raw.get("annotations"), list) or not categories:
        raise ValueError("auair_annotation_structure_invalid")
    by_name = defaultdict(list)
    for index, annotation in enumerate(raw["annotations"]):
        by_name[annotation.get("image_name")].append((index, annotation))
    result = []
    for original in items:
        item = dict(original)
        if not item["is_valid"]:
            result.append(item)
            continue
        name = item["source_metadata"].get("pair_key")
        matches = by_name[name]
        if not name or len(matches) != 1:
            raise ValueError("auair_exact_frame_annotation_pair_missing_or_ambiguous")
        index, row = matches[0]
        width, height = item["image_info"]["width"], item["image_info"]["height"]
        if row.get("image_width:") != width or row.get("image_height") != height:
            raise ValueError("auair_source_annotation_dimensions_mismatch")
        if any(key not in row for key in STATE_KEYS) or not all(_finite(row[key]) for key in STATE_KEYS if key not in {"platform", "time"}):
            raise ValueError("auair_state_fields_missing_or_nonfinite")
        timestamp = row["time"]
        if not isinstance(timestamp, dict) or any(not _finite(timestamp.get(key)) for key in ("year", "month", "day", "hour", "min", "sec", "ms")):
            raise ValueError("auair_raw_time_fields_invalid")
        boxes = []
        for position, box in enumerate(row.get("bbox", [])):
            if any(not _finite(box.get(key)) for key in ("top", "left", "height", "width")):
                raise ValueError("auair_box_nonfinite")
            left, top, box_width, box_height = (box[key] for key in ("left", "top", "width", "height"))
            class_id = box.get("class")
            if not isinstance(class_id, int) or not 0 <= class_id < len(categories):
                raise ValueError("auair_box_class_invalid")
            if left < 0 or top < 0 or box_width <= 0 or box_height <= 0 or left + box_width > width or top + box_height > height:
                raise ValueError("auair_box_outside_native_image")
            boxes.append({"source_box_index": position, "source_box": box,
                          "xyxy_native_pixels": [left, top, left + box_width, top + box_height],
                          "class_id": class_id, "class_name": categories[class_id]})
        folder = Path(output) / item["sample_id"]
        folder.mkdir(parents=True, exist_ok=True)
        evidence = {"source_annotation_asset_id": source["asset_id"], "source_annotation_sha256": source["sha256"],
                    "source_row_index": index, "source_image_name": name,
                    "pairing_method": "exact_native_image_name", "native_image_asset_id": item["source_asset_id"]}
        state = {"schema_version": "auair-native-state-1.0", **evidence,
                 "raw_state": {key: row[key] for key in STATE_KEYS}, "raw_source_row": row,
                 "unit_status": "preserved_source_values_not_normalized",
                 "time_semantics": "raw_time_ms_field_ambiguous_not_converted_to_ros_or_unix",
                 "coordinate_status": "source_axes_not_authoritatively_confirmed",
                 "action_semantics": "observed_source_state_not_control_command_or_action_gt",
                 "training_eligible": False}
        annotation = {"schema_version": "auair-native-objects-1.0", **evidence,
                      "image_width": width, "image_height": height,
                      "boxes": boxes, "source_categories": categories,
                      "original_licenses": raw.get("licenses"), "license_status": "conflicting_requires_review",
                      "vlm_called": False, "annotation_origin": "official_dataset_not_generated"}
        atomic_json(folder / "source_state.json", state)
        atomic_json(folder / "source_objects.json", annotation)
        item.update(state_files=[f"media/{item['sample_id']}/source_state.json"],
                    annotation_files=[f"media/{item['sample_id']}/source_objects.json"],
                    modalities=["image", "gps", "altitude", "source_linear_velocity", "source_orientation", "object_boxes"],
                    annotation_status="imported_native_source_annotations", training_eligible=False,
                    rights_status="needs_review", time_range_ns=None)
        item["alignment_info"] = {"status": "source_name_paired", **evidence,
                                  "time_sync_performed": False, "source_timestamp_converted": False,
                                  "independent_sync_evidence": "not_available", "cross_sensor_sync_claim": False}
        item["synchronization"] = "source_image_name_paired_clock_semantics_unverified"
        item["segmentation_info"] = {"status": "not_run", "reason": "three_native_frames_are_sparse_subset_not_complete_flight"}
        item["annotation_info"] = {"status": "imported_native_source_annotations", **evidence,
                                   "box_count": len(boxes), "boxes_in_native_bounds": True,
                                   "vlm_called": False, "action_labels": "not_provided",
                                   "imu_raw_acceleration_or_gyro": "not_in_this_annotation"}
        item["state_info"] = {"status": "imported_raw_values", "units": "needs_authoritative_confirmation",
                              "coordinates": "needs_authoritative_confirmation", "controls_present": False,
                              "time_field": "raw_time.ms_preserved_not_interpreted"}
        item["usage_eligibility"] = {"pipeline_review": "passed", "image_semantics": "blocked_license_review",
                                     "video_wm": "blocked_sparse_frames_no_native_video",
                                     "action_wma": "blocked_no_controls_unconfirmed_units_coordinates_time"}
        result.append(item)
    return result
