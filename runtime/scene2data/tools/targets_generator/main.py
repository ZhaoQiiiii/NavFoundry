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


class PointTarget:
    def __init__(self, targets_num, grid_ctx, start_id=0):
        self.targets_num = targets_num
        self.grid_ctx = grid_ctx

    def generate_targets_path(self, deadline=None):
        utils._check_deadline(deadline)

        #
        # 1. 生成初始位置
        #

        start_pos = utils.sample_start_position(self.grid_ctx, deadline=deadline)
        if start_pos is None:
            return []

        min_dist, max_dist = utils.calc_distance_constraints(self.grid_ctx)

        #
        # 2. 回溯生成随机目标点序列
        #

        def backtrack(last_pos, depth):
            if depth == self.targets_num:
                return []

            for _ in range(100):
                utils._check_deadline(deadline)
                cur_pos = self.generate_random_point()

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

        start_node = {"id": 0, "pos": start_pos, "item": None}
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
        # 4. 路径去重 (基于位置哈希, 四舍五入到小数点后 2 位)
        #

        pos_key = tuple((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in path_points)

        seen_orders = self.grid_ctx.setdefault("seen_orders", set())
        if pos_key in seen_orders:
            return []
        seen_orders.add(pos_key)

        return targets_path

    def generate_raw_prompts(self, group_id, targets_path):
        prompts = ["Group " + str(group_id)]

        for node in targets_path[1:]:
            x, y, z = node["pos"]
            prompts.append(f"Move to ({x:.2f}, {y:.2f}, {z:.2f})")

        return "\n".join(prompts)

    def generate_random_point(self):
        # 在占据栅格的 XY 范围内随机采样一个点
        height_range = utils.DEFAULT_HEIGHT_RANGE
        origin = self.grid_ctx["origin"]
        dims = self.grid_ctx["dims"]
        res = self.grid_ctx["resolution"]

        x_min = origin[0]
        x_max = origin[0] + dims[0] * res
        y_min = origin[1]
        y_max = origin[1] + dims[1] * res

        wx = random.uniform(x_min, x_max)
        wy = random.uniform(y_min, y_max)
        wz = random.uniform(*height_range)
        return [wx, wy, wz]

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
        grid_ctx = mesh_grid.load_mesh_grid(scene_path)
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
    print(
        f"[Point Target] 栅格 dims={grid_ctx['dims']} "
        f"占据={int(np.count_nonzero(grid_ctx['occ']))} "
        f"安全={int(np.count_nonzero(grid_ctx['safe_mask']))}"
    )
    print(
        f"[Point Target] 构图 {loaded_at - started:.2f}s, "
        f"连通预计算 {prepared_at - loaded_at:.2f}s"
    )

    generator = PointTarget(targets_num, grid_ctx, start_id=start_id)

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
    )

    try:
        while valid_groups_num < groups_num:
            utils._check_deadline(deadline)

            targets_path = generator.generate_targets_path(deadline=deadline)

            if not targets_path or len(targets_path) < 2:
                failed_count += 1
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
        f"[Point Target] 选点 {sampling_elapsed:.2f}s, "
        f"生成 {valid_groups_num}/{groups_num} 组"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
