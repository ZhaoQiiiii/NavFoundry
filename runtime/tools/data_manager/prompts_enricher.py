#!/usr/bin/env python3

import argparse
import os
import re
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


SYSTEM_PROMPT = (
    "You are an assistant that rewrites indoor drone navigation instructions. "
    "You will see several frames captured in time order by the drone's first-person "
    "front-facing camera during one flight, plus a short original navigation instruction. "
    "Based on the visible scene and path, rewrite the original instruction into a natural, "
    "coherent English navigation description that mentions landmarks along the way and their directions. "
    "Do not add any new action commands beyond the original instruction's goal; only describe the path and surroundings. "
    "Output only the rewritten instruction itself — no explanation, no numbering, "
    "and do not mention 'image', 'picture', or 'frame'. The rewritten instruction must be no more than 30 words."
)

USER_PROMPT_TEMPLATE = (
    "Original navigation instruction: {instruction} \n\n"
    "The images above are key frames captured in order by the drone's front camera "
    "during this navigation (from start to approaching the target). "
    "Rewrite the original instruction into a single English navigation description "
    "that is concise and does not exceed 30 words. Do not introduce any additional navigational commands; "
    "only enrich the original with visual landmarks and directions."
)


def make_client():
    try:
        from inference_client import ClientConfig, InferenceClient
    except ImportError as e:
        print(f"[Prompts Enricher] 推理客户端不可用: {e}", file=sys.stderr)
        return None

    cfg = ClientConfig.from_env()
    client = InferenceClient(cfg)

    if not client.health_check(timeout=5.0):
        print("[Prompts Enricher] VLM 服务不可达，将跳过所有丰富化，保留原指令！", file=sys.stderr)
        return None

    print(f"[Prompts Enricher] 推理服务: {cfg.base_url} | 模型: {cfg.model or '(未指定)'}")
    return client


def enrich(scene_dir, max_frames, client):
    # 解析 prompts.txt
    scene_plans_dir = os.path.join(scene_dir, "scene_plans")
    prompts = parse_prompts(scene_plans_dir)

    # 丰富化 prompts
    results = []
    for i, p in enumerate(prompts, 1):
        tag = f"[G{p['group']}T{p['target_idx']}]"

        if client is None:
            enriched = p["instruction"]  # 服务不可用,直接沿用原始
            frames = []
        else:
            frames = find_front_frames(scene_dir, p["group"], p["target_idx"], max_frames)
            if not frames:
                print(f"[Prompts Enricher] {tag} 无前视帧，保留原指令！")
                enriched = p["instruction"]
            else:
                user_prompt = USER_PROMPT_TEMPLATE.format(instruction=p["instruction"])
                try:
                    enriched = client.chat_with_images(user_prompt, frames, system=SYSTEM_PROMPT).strip()
                    print(f"[Prompts Enricher] {tag} ✓ {enriched}")
                except Exception as e:
                    print(f"[Prompts Enricher] {tag} ✗ VLM 失败({e})，保留原指令！")
                    enriched = p["instruction"]

        results.append(
            {
                "group": p["group"],
                "target_idx": p["target_idx"],
                "original": p["instruction"],
                "enriched": enriched,
                "num_frames": len(frames),
            }
        )

    return results


def write_enriched_txt(results, scene_plans_dir):
    # results → enriched_prompts.txt

    path = os.path.join(scene_plans_dir, "enriched_prompts.txt")
    ordered = sorted(results, key=lambda r: (r["group"], r["target_idx"]))
    lines = []
    cur_group = None
    for r in ordered:
        if r["group"] != cur_group:
            cur_group = r["group"]
            lines.append(f"Group {cur_group}")
        lines.append(r["enriched"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def parse_prompts(scene_plans_dir):
    # prompts.txt → [{group, target_idx, instruction}]

    path = os.path.join(scene_plans_dir, "prompts.txt")
    if not os.path.exists(path):
        print(f"[Prompts Enricher] 错误: 找不到 {path}", file=sys.stderr)
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    prompts = []
    group = None
    target_idx = 0
    for line in lines:
        if line.startswith("Group "):
            group = int(line.replace("Group ", ""))
            target_idx = 0
            continue
        instruction = re.sub(r"\s*#\d+", "", line).strip()  # 去掉 #ID
        prompts.append({"group": group, "target_idx": target_idx, "instruction": instruction})
        target_idx += 1
    return prompts


def find_front_frames(scene_dir, group, target_idx, max_frames):
    # 抽取 Front Images

    group_dir = os.path.join(scene_dir, str(group))
    if not os.path.isdir(group_dir):
        return []

    for exec_name in sorted(
        (d for d in os.listdir(group_dir) if os.path.isdir(os.path.join(group_dir, d)) and d.isdigit()),
        key=int,
    ):
        exec_dir = os.path.join(group_dir, exec_name)
        subs = sorted(
            (d for d in os.listdir(exec_dir) if os.path.isdir(os.path.join(exec_dir, d)) and d.isdigit()),
            key=int,
        )
        if target_idx >= len(subs):
            continue
        front_dir = os.path.join(exec_dir, subs[target_idx], "images", "front")
        if not os.path.isdir(front_dir):
            continue
        frames = sorted(f for f in os.listdir(front_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if frames:
            return [os.path.join(front_dir, frames[i]) for i in sample_frames(len(frames), max_frames)]
    return []


def sample_frames(n, max_frames):
    # Case 1: max_frames <= 1 → return first frame
    if max_frames <= 1:
        return [0]

    # Case 2: n <= max_frames → return all frames
    if n <= max_frames:
        return list(range(n))

    # Case 3: n > max_frames → uniformly sample to get max_frames
    return [round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)]


def main():
    parser = argparse.ArgumentParser(description="采集提示词丰富化")
    parser.add_argument("--scene_dir", required=True, help="采集数据场景目录")
    parser.add_argument("--max_frames", type=int, default=10, help="最大抽样帧数")
    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    scene_plans_dir = os.path.join(scene_dir, "scene_plans")

    client = make_client()
    results = enrich(scene_dir, args.max_frames, client)

    if client is not None:
        txt_path = write_enriched_txt(results, scene_plans_dir)
        print(f"[Prompts Enricher] 结果已保存: {txt_path}")
    else:
        print("[Prompts Enricher] VLM 不可用，直接使用原始 prompts.txt！")


if __name__ == "__main__":
    main()
