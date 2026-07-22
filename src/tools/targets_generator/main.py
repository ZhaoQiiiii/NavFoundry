#!/usr/bin/env python3

import argparse
import os
import shutil
import sys

import utils
from modes import object_target, orbit_target, point_target
from tqdm import tqdm

MAX_CONSECUTIVE_FAILURES = 200  # 连续失败阈值

FACTORY = {
    "point": point_target.PointTarget,
    "object": object_target.ObjectTarget,
    "orbit": orbit_target.OrbitTarget,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["point", "object", "orbit"])
    parser.add_argument("--groups-num", type=int, required=True, help="任务组数量")
    parser.add_argument("--targets-num", type=int, default=None, help="每组目标点数量")
    parser.add_argument("--scene-path", required=True, help="场景目录")
    parser.add_argument("--tasks-path", required=True, help="任务输出目录")
    parser.add_argument("--start-id", type=int, required=True, help="起始任务组编号")
    args = parser.parse_args()

    groups_num = args.groups_num
    targets_num = args.targets_num
    scene_path = args.scene_path
    tasks_path = args.tasks_path
    start_id = args.start_id
    mode = args.mode

    #
    # 1. 加载数据
    #

    scene_name = os.path.basename(os.path.normpath(scene_path))
    labels_file = os.path.join(scene_path, "labels.json")
    tasks_file = os.path.join(tasks_path, "all_tasks.txt")
    prompts_file = os.path.join(tasks_path, "prompts.txt")

    if os.path.exists(tasks_path):
        shutil.rmtree(tasks_path)
    os.makedirs(tasks_path)

    if not os.path.exists(labels_file):
        print(f"错误: labels.json 不存在: {labels_file}")
        sys.exit(1)

    grid_ctx = utils.load_occ_grid(scene_path)
    labels_data = utils.read_labels_data(labels_file)
    raw_labels, viz_labels = utils.clean_labels_data(labels_data)

    generator = FACTORY[mode](raw_labels, targets_num, grid_ctx)

    #
    # 2. 主循环
    #

    valid_groups_num = 0
    failed_count = 0
    task_contents = []
    prompts_content = []

    init_nc = getattr(generator, "neighbor_check", 1)
    round_num = 0

    pbar = tqdm(
        total=groups_num,
        desc=f"[{mode.capitalize()} Target]",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}{postfix}]",
    )

    for nc in range(init_nc, -1, -1):
        if valid_groups_num >= groups_num:
            break

        round_num += 1
        if hasattr(generator, "neighbor_check"):
            generator.neighbor_check = nc
        grid_ctx["start_pool_idx"] = 0

        consecutive_failures = 0

        while valid_groups_num < groups_num:
            result = generator.generate_targets_path()

            if isinstance(result, tuple):
                targets_path, center = result
            else:
                targets_path, center = result, None

            if len(targets_path) < (targets_num or 1) + 1:
                failed_count += 1
                consecutive_failures += 1
                pbar.set_postfix({"轮次": round_num, "失败次数": failed_count})

                pool_exhausted = grid_ctx.get("start_pool_idx", 0) >= len(grid_ctx.get("start_pool", []))
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES or pool_exhausted:
                    reason = "起点池耗尽" if pool_exhausted else f"连续 {consecutive_failures} 次失败"
                    print(f"\n[{mode.capitalize()} Target] " f"{reason}, 切换至轮次 {round_num + 1}")
                    break
                continue

            consecutive_failures = 0
            valid_groups_num += 1
            pbar.update(1)
            pbar.set_postfix({"轮次": round_num, "失败次数": failed_count})

            task_contents.append(utils.targets_path_to_txt(targets_path, start_id, center=center))

            # Floor Plan
            items_id = {node["item"]["ins_id"] for node in targets_path if node.get("item")}
            image_path = os.path.join(tasks_path, f"floor_plan_{start_id}.png")
            pickle_path = os.path.join(tasks_path, f"floor_plan_{start_id}.pickle")

            if items_id:
                merged_viz = utils.merge_labels(viz_labels, raw_labels, items_id)
                temp_pickle_path = utils.plot_floor_plan(merged_viz, highlighted_ids=items_id)
            else:
                temp_pickle_path = utils.plot_floor_plan(viz_labels)
            generator.render_floor_plan(targets_path, temp_pickle_path, pickle_path, image_path, scene_name)
            os.unlink(temp_pickle_path)

            prompts_content.append(generator.generate_raw_prompts(start_id, targets_path))
            start_id += 1

    pbar.close()

    #
    # 4. 写入数据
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
