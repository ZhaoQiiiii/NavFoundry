#!/usr/bin/env python3

import argparse
import os
import sys
import time

import utils
from modes import object_target, orbit_target, pattern_target, point_target
from tqdm import tqdm

FACTORY = {
    "point": point_target.PointTarget,
    "object": object_target.ObjectTarget,
    "orbit": orbit_target.OrbitTarget,
    "pattern": pattern_target.PatternTarget,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["point", "object", "orbit", "pattern"])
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
    mode = args.mode
    timeout = args.timeout

    #
    # 1. 加载数据
    #

    scene_name = os.path.basename(os.path.normpath(scene_path))
    labels_file = os.path.join(scene_path, "labels.json")
    tasks_file = os.path.join(tasks_path, "all_tasks.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")
    os.makedirs(tasks_path, exist_ok=True)

    if not os.path.exists(labels_file):
        print(f"错误: labels.json 不存在: {labels_file}")
        sys.exit(1)

    grid_ctx = utils.load_occ_grid(scene_path)
    labels_data = utils.read_labels_data(labels_file)
    raw_labels, viz_labels = utils.clean_labels_data(labels_data)

    generator = FACTORY[mode](raw_labels, targets_num, grid_ctx, start_id=start_id)

    #
    # 2. 主循环
    #

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []

    init_nc = utils.DEFAULT_NEIGHBOR_CHECK
    round_num = 0

    nc_rounds = range(init_nc, -1, -1)

    pbar = tqdm(
        total=groups_num,
        desc=f"[{mode.capitalize()} Target]",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
    )

    start_time = time.time()
    timed_out = False

    for nc in nc_rounds:
        if valid_groups_num >= groups_num or timed_out:
            break

        round_num += 1
        utils.DEFAULT_NEIGHBOR_CHECK = nc
        grid_ctx["tried_this_group"] = set()
        failed_count = 0

        while valid_groups_num < groups_num:
            if timeout and time.time() - start_time > timeout:
                timed_out = True
                print(f"\n[{mode.capitalize()} Target] 生成超时 ({timeout}s), 返回已生成 {valid_groups_num} 组")
                break

            result = generator.generate_targets_path()

            if isinstance(result, tuple):
                targets_path, center = result
            else:
                targets_path, center = result, None

            if targets_path is None or len(targets_path) < 2:
                failed_count += 1
                pool = grid_ctx.get("start_pool", [])
                pool_size = len(pool)
                consumed = len(grid_ctx.get("used_start_positions", set())) + len(
                    grid_ctx.get("tried_this_group", set())
                )
                pbar.set_postfix({"轮次": round_num, "失败次数": f"{failed_count}/{pool_size}"})

                if pool and consumed >= pool_size:
                    if nc > 0:
                        print(f"\n[{mode.capitalize()} Target] 起点池耗尽, 切换至轮次 {round_num + 1}")
                    else:
                        print(f"\n[{mode.capitalize()} Target] 起点池耗尽, 轮次用尽，终止生成！")
                    break
                continue

            # 成功
            valid_groups_num += 1
            pbar.update(1)
            pool_size = len(grid_ctx.get("start_pool", []))
            pbar.set_postfix({"轮次": round_num, "失败次数": f"{failed_count}/{pool_size}"})

            # 记录成功使用的起点 + 清空本轮任务组尝试记录
            last_start = grid_ctx.get("_last_start_pos")
            if last_start is not None:
                grid_ctx.setdefault("used_start_positions", set()).add(last_start)
            grid_ctx["tried_this_group"] = set()

            task_contents.append(utils.targets_path_to_txt(targets_path, start_id, center=center))

            # Floor Plan
            items_id = {node["item"]["ins_id"] for node in targets_path if node.get("item")}
            image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
            pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")

            merged_viz = utils.merge_labels(viz_labels, raw_labels, items_id)
            utils.render_floor_plan(merged_viz, targets_path, scene_name, image_path, pickle_path, generator.draw_yaw)

            prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
            start_id += 1

    pbar.close()

    #
    # 3. 写入数据
    #

    with open(tasks_file, "w", encoding="utf-8") as f:
        f.write("\n".join(task_contents) + "\n")
    with open(prompts_file, "w", encoding="utf-8") as f:
        f.write("\n".join(prompts_content) + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
