#!/bin/bash
# 仅开发用的多地图导航对比：候选 PCD 只进入隔离场景副本的固定文件。
# 正式采集入口不调用本脚本，也不接受任何地图选择参数。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../config.sh"
SCENE_PLAN_TOOL="$COLLECTION_ROOT/tools/batch_collection/scene_plan.py"
RUN_ATTEMPT="$SCRIPTS_ROOT/host/run_attempt.sh"
EVALUATE_TOOL="$COLLECTION_ROOT/tools/navigation_eval/evaluate_runs.py"
EVAL_PY="$COLLECTION_ROOT/.venv/bin/python"
[ -x "$EVAL_PY" ] || EVAL_PY="python3"

usage() {
    cat >&2 <<'EOF'
用法:
  compare_map_sources.sh --scene-dir DIR --plan-dir DIR \
      --candidate-pcd FILE [--candidate-pcd FILE ...] \
      --workspace-dir DIR --output-dir DIR --repeats N \
      [--prepare-only] [--reference-mesh FILE --reference-frame splat-transform|world] \
      [--groups LIST] [--timeout SEC] [--image IMAGE] [--gpu UUID|all]

说明:
  - 仅开发对比脚本；每个候选被复制到隔离场景的 output/mesh_surface.pcd。
  - --plan-dir 需包含 plan.json、all_tasks.txt、prompts.txt、offset.txt。
  - 候选文件名决定名称: mesh_surface.pcd -> final, 3dgs.pcd -> gaussian,
    *faces*.pcd -> faces，其余取文件名主干。
  - --prepare-only 只准备隔离场景与冻结计划，不启动容器。
EOF
}

die() {
    echo "compare_map_sources.sh: $*" >&2
    exit 2
}

SCENE_DIR=""
PLAN_DIR=""
WORKSPACE_DIR=""
OUTPUT_DIR=""
REPEATS=3
PREPARE_ONLY=0
REFERENCE_MESH=""
REFERENCE_FRAME="splat-transform"
GROUP_FILTER=""
ATTEMPT_TIMEOUT=3600
IMAGE="$CONTAINER_IMAGE"
GPU=""
CANDIDATE_FILES=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --scene-dir) SCENE_DIR="${2:?missing value for $1}"; shift 2 ;;
        --plan-dir) PLAN_DIR="${2:?missing value for $1}"; shift 2 ;;
        --candidate-pcd) CANDIDATE_FILES+=("${2:?missing value for $1}"); shift 2 ;;
        --workspace-dir) WORKSPACE_DIR="${2:?missing value for $1}"; shift 2 ;;
        --output-dir) OUTPUT_DIR="${2:?missing value for $1}"; shift 2 ;;
        --repeats) REPEATS="${2:?missing value for $1}"; shift 2 ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        --reference-mesh) REFERENCE_MESH="${2:?missing value for $1}"; shift 2 ;;
        --reference-frame) REFERENCE_FRAME="${2:?missing value for $1}"; shift 2 ;;
        --groups) GROUP_FILTER="${2:?missing value for $1}"; shift 2 ;;
        --timeout) ATTEMPT_TIMEOUT="${2:?missing value for $1}"; shift 2 ;;
        --image) IMAGE="${2:?missing value for $1}"; shift 2 ;;
        --gpu) GPU="${2:?missing value for $1}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "未知参数: $1" ;;
    esac
done

[ -n "$SCENE_DIR" ] && [ -d "$SCENE_DIR" ] || die "--scene-dir 必须是已存在目录"
[ -n "$PLAN_DIR" ] && [ -d "$PLAN_DIR" ] || die "--plan-dir 必须是已存在目录"
[ -f "$PLAN_DIR/plan.json" ] || die "--plan-dir 缺少 plan.json"
for name in all_tasks.txt prompts.txt offset.txt; do
    [ -f "$PLAN_DIR/$name" ] || die "--plan-dir 缺少 $name"
done
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || die "--repeats 必须是正整数"
if [ -n "$REFERENCE_MESH" ] && [ ! -f "$REFERENCE_MESH" ]; then
    die "--reference-mesh 不存在: $REFERENCE_MESH"
fi
case "$REFERENCE_FRAME" in
    splat-transform|world) ;;
    *) die "--reference-frame 必须是 splat-transform 或 world" ;;
esac
[ "${#CANDIDATE_FILES[@]}" -ge 2 ] || die "至少需要两个 --candidate-pcd 做对比"

if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="$REPO_ROOT/pipelines/scene2data/logs/map_comparison/$(date +%Y%m%d_%H%M%S)"
fi
if [ -z "$WORKSPACE_DIR" ]; then
    WORKSPACE_DIR="$OUTPUT_DIR/workspace"
fi
mkdir -p "$OUTPUT_DIR" "$WORKSPACE_DIR"
EXPERIMENT_ID="$(basename "$OUTPUT_DIR")"
OUTPUT_DIR="$(realpath "$OUTPUT_DIR")"
WORKSPACE_DIR="$(realpath "$WORKSPACE_DIR")"

SCENE_DIR="$(realpath "$SCENE_DIR")"
PLAN_DIR="$(realpath "$PLAN_DIR")"
[ -n "$REFERENCE_MESH" ] && REFERENCE_MESH="$(realpath "$REFERENCE_MESH")"
DATASET_NAME="$(basename "$(dirname "$SCENE_DIR")")"
SCENE_NAME="$(basename "$SCENE_DIR")"

candidate_name_for() {
    local stem
    stem="$(basename "$1")"
    stem="${stem%.*}"
    case "$stem" in
        mesh_surface|final) echo "final" ;;
        *gaussian*|3dgs|center) echo "gaussian" ;;
        *faces*) echo "faces" ;;
        *) echo "$stem" | tr -c 'A-Za-z0-9_.-' '-' | sed -e 's/^-*//' -e 's/-*$//' ;;
    esac
}

CANDIDATES=()
declare -A CANDIDATE_PCD=()
for candidate_file in "${CANDIDATE_FILES[@]}"; do
    [ -f "$candidate_file" ] && [ -s "$candidate_file" ] || die "候选 PCD 不存在或为空: $candidate_file"
    candidate_name="$(candidate_name_for "$candidate_file")"
    [ -n "$candidate_name" ] || die "无法从候选文件推导名称: $candidate_file"
    [[ "$candidate_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "非法候选名: $candidate_name"
    [ -z "${CANDIDATE_PCD[$candidate_name]:-}" ] || die "候选名重复: $candidate_name"
    CANDIDATE_PCD["$candidate_name"]="$(realpath "$candidate_file")"
    CANDIDATES+=("$candidate_name")
done

sha256_of() {
    sha256sum "$1" | awk '{print $1}'
}

link_or_copy() {
    local src="$1" dst="$2"
    mkdir -p "$(dirname "$dst")"
    cp -al "$src" "$dst" 2>/dev/null || cp -a "$src" "$dst"
}

snapshot_scene() {
    find "$SCENE_DIR" -maxdepth 2 -type f -print0 | sort -z | xargs -0 sha256sum > "$1"
}

read_plan_metadata() {
    python3 - "$PLAN_DIR/plan.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    plan = json.load(handle)
print(
    plan.get("target_type", "point"),
    plan.get("yaw_mode", "LOOK_TARGET"),
    int(bool(plan.get("discrete", True))),
    int(plan.get("executions_num", 1)),
    int(plan.get("targets_num", 0)),
    int(plan.get("groups_requested", len(plan.get("groups", [])))),
)
PY
}

snapshot_scene "$OUTPUT_DIR/original_before.txt"
read -r TARGET_TYPE YAW_MODE DISCRETE EXECUTIONS TARGETS GROUPS_REQUESTED < <(read_plan_metadata) \
    || die "无法读取计划元数据"

: > "$OUTPUT_DIR/candidate_names.txt"
for candidate_name in "${CANDIDATES[@]}"; do
    candidate_pcd="${CANDIDATE_PCD[$candidate_name]}"
    candidate_root="$WORKSPACE_DIR/$candidate_name"
    candidate_scene="$candidate_root/$DATASET_NAME/$SCENE_NAME"
    candidate_plan="$candidate_root/plan"
    case "$(realpath -m "$candidate_root")" in
        "$WORKSPACE_DIR"/*) ;;
        *) die "候选目录越界: $candidate_root" ;;
    esac
    case "$(realpath "$candidate_pcd")" in
        "$(realpath -m "$candidate_root")"/*) die "候选 PCD 位于将被清理的目录: $candidate_pcd" ;;
    esac
    echo "[compare] 准备候选 $candidate_name"
    rm -rf "$candidate_root"
    mkdir -p "$candidate_scene/output" "$candidate_plan"

    for rel in occupancy.json occupancy.png; do
        [ -f "$SCENE_DIR/$rel" ] || continue
        link_or_copy "$SCENE_DIR/$rel" "$candidate_scene/$rel" || die "复制失败: $rel"
    done
    for rel in output/3dgs.ply output/3dgs.collision.glb; do
        [ -f "$SCENE_DIR/$rel" ] || die "原场景缺少 $rel"
        link_or_copy "$SCENE_DIR/$rel" "$candidate_scene/$rel" || die "复制失败: $rel"
    done
    cp -- "$candidate_pcd" "$candidate_scene/output/mesh_surface.pcd" || die "复制候选 PCD 失败"
    [ -s "$candidate_scene/output/mesh_surface.pcd" ] || die "候选 PCD 为空"
    candidate_meta="${candidate_pcd%.*}.meta.json"
    [ -f "$candidate_meta" ] && cp "$candidate_meta" "$candidate_scene/output/mesh_surface.meta.json"

    cp -a "$PLAN_DIR"/. "$candidate_plan"/ || die "复制冻结任务失败"
    rm -f "$candidate_plan/plan.json"
    python3 "$SCENE_PLAN_TOOL" build \
        --tasks-dir "$candidate_plan" --plan-out "$candidate_plan/plan.json" \
        --scene-dir "$candidate_scene" --scene-key "$candidate_name" \
        --target-type "$TARGET_TYPE" --yaw-mode "$YAW_MODE" \
        --discrete "$DISCRETE" --executions "$EXECUTIONS" \
        --targets-num "$TARGETS" --groups-requested "$GROUPS_REQUESTED" \
        || die "生成候选计划失败: $candidate_name"
    python3 "$SCENE_PLAN_TOOL" validate \
        --plan-file "$candidate_plan/plan.json" --tasks-dir "$candidate_plan" \
        || die "候选计划校验失败: $candidate_name"
    mkdir -p "$OUTPUT_DIR/$candidate_name"
    cp "$candidate_plan/plan.json" "$OUTPUT_DIR/$candidate_name/plan.json"
    echo "$candidate_name" >> "$OUTPUT_DIR/candidate_names.txt"
    echo "  场景: $candidate_scene"
    echo "  PCD:  $candidate_scene/output/mesh_surface.pcd ($(sha256_of "$candidate_pcd"))"
done

snapshot_scene "$OUTPUT_DIR/original_after.txt"
cmp -s "$OUTPUT_DIR/original_before.txt" "$OUTPUT_DIR/original_after.txt" \
    || die "原场景文件在准备过程中发生变化"

python3 - "$OUTPUT_DIR/experiment.json" "$OUTPUT_DIR/candidate_names.txt" \
    "$SCENE_DIR" "$PLAN_DIR" "$WORKSPACE_DIR" "$REPEATS" "$REFERENCE_MESH" \
    "$REFERENCE_FRAME" "$IMAGE" "$GPU" "$ATTEMPT_TIMEOUT" "$GROUP_FILTER" "$EXPERIMENT_ID" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
import time

(
    manifest_path,
    names_path,
    scene_dir,
    plan_dir,
    workspace_dir,
    repeats,
    reference_mesh,
    reference_frame,
    image,
    gpu,
    timeout,
    groups,
    experiment_id,
) = sys.argv[1:14]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_id(name):
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", name],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unchecked"


dataset = os.path.basename(os.path.dirname(scene_dir))
scene = os.path.basename(scene_dir)
candidates = {}
with open(names_path, encoding="utf-8") as handle:
    for line in handle:
        name = line.strip()
        if not name:
            continue
        plan = json.load(open(os.path.join(workspace_dir, name, "plan", "plan.json"), encoding="utf-8"))
        pcd = os.path.join(workspace_dir, name, dataset, scene, "output", "mesh_surface.pcd")
        candidates[name] = {
            "pcd": pcd,
            "pcd_sha256": sha256(pcd),
            "input_sha256": plan.get("inputs", {}).get("output/mesh_surface.pcd", {}).get("sha256"),
            "scene_dir": os.path.join(workspace_dir, name, dataset, scene),
            "plan_dir": os.path.join(workspace_dir, name, "plan"),
            "plan_sha256": plan.get("plan_sha256"),
        }

first_name = next(iter(candidates))
first_plan = json.load(open(os.path.join(workspace_dir, first_name, "plan", "plan.json"), encoding="utf-8"))
payload = {
    "schema": "zero-foundry/map-comparison-v1",
    "plan_config": {
        key: first_plan.get(key)
        for key in ("target_type", "yaw_mode", "discrete", "executions_num", "targets_num", "groups_requested")
    },
    "experiment_id": experiment_id,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "scene_dir": scene_dir,
    "plan_dir": plan_dir,
    "tasks": {
        name: sha256(os.path.join(plan_dir, name)) if os.path.isfile(os.path.join(plan_dir, name)) else None
        for name in ("all_tasks.txt", "prompts.txt", "offset.txt")
    },
    "workspace_dir": workspace_dir,
    "repeats": int(repeats),
    "reference_mesh": reference_mesh or None,
    "reference_mesh_sha256": sha256(reference_mesh) if reference_mesh else None,
    "reference_frame": reference_frame if reference_mesh else None,
    "image": image,
    "image_id": image_id(image),
    "gpu": gpu or None,
    "attempt_timeout": int(timeout),
    "group_ids": groups or None,
    "candidates": candidates,
}
with open(manifest_path, "w", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
[ -f "$OUTPUT_DIR/experiment.json" ] || die "写入 experiment.json 失败"

if [ "$PREPARE_ONLY" -eq 1 ]; then
    if command -v docker >/dev/null 2>&1 && docker image inspect "$IMAGE" >/dev/null 2>&1; then
        for candidate_name in "${CANDIDATES[@]}"; do
            candidate_scene="$WORKSPACE_DIR/$candidate_name/$DATASET_NAME/$SCENE_NAME"
            docker run --rm --entrypoint bash --user "$(id -u):$(id -g)" \
                -v "$WORKSPACE_DIR:$WORKSPACE_DIR:ro" "$IMAGE" \
                -c "test -r '$candidate_scene/output/mesh_surface.pcd' && test -r '$candidate_scene/output/3dgs.ply'" \
                >/dev/null 2>&1 || die "容器不可读候选场景: $candidate_scene"
        done
        echo "[compare] 容器挂载可读性检查通过"
    else
        echo "[compare] 警告: docker 或镜像 $IMAGE 不可用，跳过挂载可读性检查" >&2
    fi
    echo "[compare] prepare-only 完成: $OUTPUT_DIR"
    exit 0
fi

run_candidate_attempt() {
    local candidate_name="$1" repeat="$2"
    local candidate_scene="$WORKSPACE_DIR/$candidate_name/$DATASET_NAME/$SCENE_NAME"
    local candidate_plan="$WORKSPACE_DIR/$candidate_name/plan"
    local attempt_dir="$OUTPUT_DIR/attempts/$candidate_name/r$repeat"
    mkdir -p "$attempt_dir"
    echo "[compare] 运行候选 $candidate_name（第 $repeat 轮）"
    local args=(
        --batch-dir "$OUTPUT_DIR"
        --batch-id "$EXPERIMENT_ID"
        --attempt-id "r$repeat"
        --scene-key "$candidate_name"
        --scene-dir "$candidate_scene"
        --attempt-dir "$attempt_dir"
        --collect-only
        --plan-dir "$candidate_plan"
        --target-type "$TARGET_TYPE"
        --yaw-mode "$YAW_MODE"
        --groups "$GROUPS_REQUESTED"
        --executions "$EXECUTIONS"
        --targets "$TARGETS"
        --nav-eval
        --timeout "$ATTEMPT_TIMEOUT"
        --image "$IMAGE"
    )
    [ -n "$GROUP_FILTER" ] && args+=(--group-ids "$GROUP_FILTER")
    [ -n "$GPU" ] && args+=(--gpu "$GPU")
    bash "$RUN_ATTEMPT" --datasets-dir "$WORKSPACE_DIR" "${args[@]}"
    local rc=$?

    local runs_src="$attempt_dir/navigation_eval/runs"
    if [ -d "$runs_src" ]; then
        mkdir -p "$OUTPUT_DIR/$candidate_name/runs"
        for run_dir in "$runs_src"/*/; do
            [ -d "$run_dir" ] || continue
            cp -a "$run_dir" "$OUTPUT_DIR/$candidate_name/runs/r${repeat}_$(basename "$run_dir")"
        done
    fi
    for artifact in attempt_status.json container.log; do
        [ -f "$attempt_dir/$artifact" ] && cp "$attempt_dir/$artifact" \
            "$OUTPUT_DIR/$candidate_name/r${repeat}_$artifact"
    done
    if [ -d "$attempt_dir/group_results" ]; then
        mkdir -p "$OUTPUT_DIR/$candidate_name/group_results"
        for group_result in "$attempt_dir/group_results"/*.json; do
            [ -f "$group_result" ] || continue
            cp "$group_result" \
                "$OUTPUT_DIR/$candidate_name/group_results/r${repeat}_$(basename "$group_result")"
        done
    fi
    printf '{"candidate":"%s","repeat":%d,"exit_code":%d,"attempt_dir":"%s"}\n' \
        "$candidate_name" "$repeat" "$rc" "$attempt_dir" >> "$OUTPUT_DIR/runs.jsonl"
    return "$rc"
}

for ((repeat = 1; repeat <= REPEATS; repeat++)); do
    for ((offset = 0; offset < ${#CANDIDATES[@]}; offset++)); do
        index=$(( (offset + repeat - 1) % ${#CANDIDATES[@]} ))
        candidate_name="${CANDIDATES[$index]}"
        run_candidate_attempt "$candidate_name" "$repeat" || true
    done
done

if [ -n "$REFERENCE_MESH" ]; then
    "$EVAL_PY" "$EVALUATE_TOOL" --experiment-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/eval" \
        --reference-mesh "$REFERENCE_MESH" --reference-frame "$REFERENCE_FRAME" \
        || die "导航评估失败"
else
    "$EVAL_PY" "$EVALUATE_TOOL" --experiment-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR/eval" \
        || die "导航评估失败"
fi
[ -f "$OUTPUT_DIR/eval/summary.json" ] || die "评估未生成 summary.json"
exit 0
