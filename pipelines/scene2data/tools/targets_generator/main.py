#!/usr/bin/env python3

import argparse
import math
import os
import random
import sys
import time

import numpy as np
from tqdm import tqdm

import mesh_grid
import utils

GLB_RELATIVE_PATH = os.path.join("output", "3dgs.collision.glb")
DISTURB = [0.20, 0.20, 0.0]
TARGET_RETRY_ATTEMPTS = 1000  # 每层回溯的随机目标尝试次数；有效目标稀疏时需要


class PointTarget:
    def __init__(self, targets_num, grid_ctx, start_id=0, exclusions=None,
                 start_pos=None, start_yaw=0.0):
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx
        self.exclusions = exclusions or []
        self.start_pos = start_pos
        self.start_yaw = float(start_yaw)

    def generate_targets_path(self, deadline=None):
        utils._check_deadline(deadline)

        #
        # 1. 生成初始位置
        #

        start_pos = self.start_pos
        if start_pos is None:
            start_pos = utils.sample_start_position(
                self.grid_ctx, deadline=deadline)
        else:
            resume_pos = [float(value) for value in start_pos]
            start_pos = utils.nearest_safe_start(
                resume_pos, self.grid_ctx, deadline=deadline)
            if start_pos is None:
                print("[Point Target] 续采起点附近无安全点，改用起点池")
                start_pos = utils.sample_start_position(
                    self.grid_ctx, deadline=deadline)
            elif np.linalg.norm(
                    np.asarray(start_pos) - np.asarray(resume_pos)) > 1e-6:
                print("[Point Target] 续采起点已吸附到最近安全点")
        if start_pos is None:
            return []

        min_dist, max_dist = utils.calc_distance_constraints(self.grid_ctx)

        #
        # 2. 回溯生成随机目标点序列
        #

        def backtrack(last_pos, depth):
            if depth == self.targets_num:
                return []

            for _ in range(TARGET_RETRY_ATTEMPTS):
                utils._check_deadline(deadline)
                cur_pos = self.generate_random_point()
                if cur_pos is None:
                    return None

                # Check 0: 已确认不可达的目标区域
                if utils.is_point_excluded(cur_pos, self.exclusions):
                    continue

                # Check 1: 位置安全检查
                if not utils.is_point_safe(cur_pos, self.grid_ctx):
                    continue

                # Check 2: 距离检查
                distance = float(np.linalg.norm(np.array(cur_pos) - np.array(last_pos)))
                if distance < min_dist or distance > max_dist:
                    continue

                # Check 3: 地面支撑检查
                if not utils.check_ground_below(cur_pos, self.grid_ctx):
                    continue

                # Check 4: 扰动容差区域安全检查
                if not utils.is_disturb_zone_safe(
                    cur_pos, DISTURB, self.grid_ctx, deadline=deadline
                ):
                    continue

                # Check 5: 与上一点处于同一安全连通分量
                if not utils.are_points_connected(
                    last_pos, cur_pos, self.grid_ctx, disturb=DISTURB, deadline=deadline
                ):
                    continue

                # Check 6: 连续目标之间的直线净空
                if not utils.segment_is_safe(
                    last_pos, cur_pos, self.grid_ctx, deadline=deadline
                ):
                    continue

                result = backtrack(cur_pos, depth + 1)
                if result is not None:
                    return [cur_pos] + result

            return None

        path_points = backtrack(start_pos, 0)

        if path_points is None:
            return []

        #
        # 3. 构造路径节点
        #

        start_node = {
            "id": 0, "pos": start_pos, "item": None,
            "yaw": self.start_yaw,
        }
        targets_path = [start_node]

        prev_pos = start_pos
        for i, cur_pos in enumerate(path_points):
            cur_yaw = self.calculate_target_yaw(prev_pos, cur_pos)

            node = {
                "id": i + 1,
                "pos": cur_pos,
                "yaw": cur_yaw,
                "disturb": [0.20, 0.20, 0.0],
            }
            targets_path.append(node)
            prev_pos = cur_pos

        #
        # 4. 写出前按三位小数复查规范化路径, 再登记去重
        #

        validated_path = utils.validate_output_path(
            targets_path, self.grid_ctx, deadline=deadline
        )
        if validated_path is None:
            return []

        pos_key = tuple(
            (
                round(node["pos"][0], 2),
                round(node["pos"][1], 2),
                round(node["pos"][2], 2),
            )
            for node in validated_path[1:]
        )

        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if pos_key in seen_orders:
            return []
        seen_orders.add(pos_key)

        return validated_path

    def generate_raw_prompts(self, group_id, targets_path):
        prompts = ["Group " + str(group_id)]

        for node in targets_path[1:]:
            x, y, z = node["pos"]
            prompts.append(f"Move to ({x:.2f}, {y:.2f}, {z:.2f})")

        return "\n".join(prompts)

    def generate_random_point(self):
        # 从安全候选池随机选一格, 在格内部与合法高度的交集中采样
        pool = self.grid_ctx.get("target_pool")
        if pool is None or len(pool) == 0:
            return None

        origin = np.asarray(self.grid_ctx["origin"], dtype=np.float64)
        res = float(self.grid_ctx["resolution"])
        height_low, height_high = utils.DEFAULT_HEIGHT_RANGE
        index = pool[random.randrange(len(pool))]

        low = origin + np.asarray(index, dtype=np.float64) * res
        high = low + res
        low = np.array([low[0], low[1], max(low[2], height_low)])
        high = np.array([high[0], high[1], min(high[2], height_high)])

        margin = res * 1e-6
        if np.any(high - low <= 2.0 * margin):
            point = 0.5 * (low + high)
        else:
            point = np.array(
                [
                    random.uniform(low[axis] + margin, high[axis] - margin)
                    for axis in range(3)
                ]
            )

        expected = tuple(int(value) for value in index)
        if utils.world_to_grid(point, self.grid_ctx) != expected:
            # 数值上仍落在体素边界时向格中心调整
            point = 0.5 * (low + high)
            if utils.world_to_grid(point, self.grid_ctx) != expected:
                return None
        return [float(value) for value in point]

    @staticmethod
    def calculate_target_yaw(p1, p2):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.atan2(dy, dx)


def write_outputs(tasks_path, task_contents, prompts_content):
    tasks_file = os.path.join(tasks_path, "all_tasks.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")
    os.makedirs(tasks_path, exist_ok=True)
    with open(tasks_file, "w", encoding="utf-8") as f:
        f.write("\n".join(task_contents) + "\n")
    with open(prompts_file, "w", encoding="utf-8") as f:
        f.write("\n".join(prompts_content) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups-num", type=int, required=True, help="任务组数量")
    parser.add_argument("--targets-num", type=int, default=None, help="每组目标点数量")
    parser.add_argument("--scene-path", required=True, help="场景目录")
    parser.add_argument("--tasks-path", required=True, help="任务输出目录")
    parser.add_argument("--start-id", type=int, required=True, help="起始任务组编号")
    parser.add_argument("--timeout", type=float, default=120, help="生成超时阈值(秒)")
    parser.add_argument(
        "--exclude-file",
        default="",
        help="历史目标失败区域 JSONL；命中半径内的候选点会被跳过",
    )
    parser.add_argument(
        "--start-pos", nargs=3, type=float, default=None,
        help="续采起点 x y z；省略时从起点池采样")
    parser.add_argument(
        "--start-yaw", type=float, default=0.0,
        help="续采起点 yaw（弧度）")
    args = parser.parse_args()

    groups_num = args.groups_num
    targets_num = args.targets_num
    scene_path = args.scene_path
    tasks_path = args.tasks_path
    start_id = args.start_id
    timeout = args.timeout

    started = time.monotonic()
    deadline = started + timeout if timeout and timeout > 0 else None

    #
    # 1. 加载 GLB 并在内存中构图
    #

    glb_path = os.path.join(scene_path, GLB_RELATIVE_PATH)
    print(f"[Point Target] 地图 GLB: {glb_path}")

    try:
        grid_ctx = mesh_grid.load_mesh_grid(
            scene_path,
            height_range=tuple(utils.DEFAULT_HEIGHT_RANGE),
            max_support_gap=utils.GROUND_SUPPORT_GAP_M,
            deadline=deadline,
        )
        utils._check_deadline(deadline)
    except TimeoutError:
        print(f"\n[Point Target] 生成超时 ({timeout}s), 未能完成 GLB 构图")
        write_outputs(tasks_path, [], [])
        return 0
    except (OSError, ValueError) as exc:
        print(f"[Point Target] 错误: 无法加载 collision GLB: {exc}", file=sys.stderr)
        return 1

    loaded_at = time.monotonic()

    try:
        utils.prepare_navigation_space(grid_ctx, deadline=deadline)
    except TimeoutError:
        print(f"\n[Point Target] 生成超时 ({timeout}s), 未能完成连通预计算")
        write_outputs(tasks_path, [], [])
        return 0

    prepared_at = time.monotonic()
    domain_stats = grid_ctx["boundary_stats"]
    target_pool = grid_ctx["target_pool"]
    print(
        f"[Point Target] 导航域: 来源={domain_stats['domain_source']} "
        f"主层={domain_stats['floor_layer']} "
        f"层高={domain_stats['floor_height']} "
        f"分量={domain_stats['domain_components']} "
        f"地板patch={domain_stats['floor_patches']} "
        f"域体素={domain_stats['navigation_voxels']}"
    )
    print(
        f"[Point Target] 栅格 dims={grid_ctx['dims']} "
        f"占据={int(np.count_nonzero(grid_ctx['occ']))} "
        f"安全={int(np.count_nonzero(grid_ctx['safe_mask']))} "
        f"候选={len(target_pool)}"
    )
    if domain_stats["empty_reason"]:
        print(f"[Point Target] 无可用导航域: {domain_stats['empty_reason']}")
    elif len(target_pool) == 0:
        print(
            "[Point Target] 无可用导航域: "
            "导航域被边界/障碍净空或高度/支撑约束完全排除"
        )
    print(
        f"[Point Target] 构图 {loaded_at - started:.2f}s, "
        f"连通预计算 {prepared_at - loaded_at:.2f}s"
    )

    exclusions = utils.load_exclude_points(args.exclude_file)
    if exclusions:
        print(f"[Point Target] 排除 {len(exclusions)} 个历史失败区域")
    generator = PointTarget(
        targets_num, grid_ctx, start_id=start_id, exclusions=exclusions,
        start_pos=args.start_pos, start_yaw=args.start_yaw)

    #
    # 2. 主循环
    #

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []
    sampling_started = time.monotonic()

    pbar = tqdm(
        total=groups_num,
        desc="[Point Target]",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
        disable=not sys.stderr.isatty(),
    )

    try:
        while valid_groups_num < groups_num:
            utils._check_deadline(deadline)

            targets_path = generator.generate_targets_path(deadline=deadline)

            if not targets_path or len(targets_path) < 2:
                failed_count += 1
                if generator.start_pos is not None:
                    generator.start_pos = None
                    print("\n[Point Target] 续采起点生成失败，改用起点池")
                    continue
                pool = grid_ctx.get("start_pool", [])
                consumed = len(grid_ctx.get("used_start_positions", set())) + len(
                    grid_ctx.get("tried_this_group", set())
                )
                pbar.set_postfix({"失败次数": f"{failed_count}/{len(pool)}"})
                if not pool or consumed >= len(pool):
                    print("\n[Point Target] 起点池耗尽，终止生成！")
                    break
                continue

            # 成功
            valid_groups_num += 1
            pbar.update(1)

            last_start = grid_ctx.get("_last_start_pos")
            if last_start is not None:
                grid_ctx.setdefault("used_start_positions", set()).add(last_start)
            grid_ctx["tried_this_group"] = set()

            task_contents.append(utils.targets_path_to_txt(targets_path, start_id))
            prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
            start_id += 1
    except TimeoutError:
        print(f"\n[Point Target] 生成超时 ({timeout}s), 返回已生成 {valid_groups_num} 组")
    finally:
        pbar.close()

    sampling_elapsed = time.monotonic() - sampling_started
    write_outputs(tasks_path, task_contents, prompts_content)
    print(
        f"[Point Target] 起点池: 来源={grid_ctx.get('start_pool_source')} "
        f"数量={len(grid_ctx.get('start_pool', []))}"
    )
    print(
        f"[Point Target] 选点 {sampling_elapsed:.2f}s, "
        f"生成 {valid_groups_num}/{groups_num} 组"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
