#!/usr/bin/env python3

import argparse
import json
import os
import re
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


SYSTEM_PROMPT = (
    "You are an assistant that rewrites indoor drone navigation instructions. "
    "You will see several frames captured in time order by the drone's first-person "
    "front-facing camera during one flight, plus a short original navigation instruction. "
    "Based on the visible scene and path, rewrite the original instruction into a natural, "
    "coherent English navigation description that mentions landmarks along the way and "
    "their directions. "
    "Output only the rewritten instruction itself — no explanation, no numbering, "
    "and do not mention 'image', 'picture', or 'frame'."
)

USER_PROMPT_TEMPLATE = (
    "Original navigation instruction: {instruction}\n\n"
    "The images above are key frames captured in order by the drone's front camera during "
    "this navigation (from start to approaching the target). "
    "Rewrite the original instruction into a single English navigation description, "
    "no more than 50 words."
)


def make_client():
    """尝试连接 vllm 服务;连不上则返回 None(调用方将回退到原始 prompts)。

    连接配置全部来自 INFERENCE_* 环境变量(由外层 shell 读取 .env 后注入),
    脚本内不含任何服务器地址/密码。
    """
    try:
        from inference_client import InferenceClient, ClientConfig
    except ImportError as e:
        print(f"[跳过丰富化] 无法导入 inference_client({e}),请在装有 openai + Pillow 的环境运行。")
        return None

    cfg = ClientConfig.from_env()
    client = InferenceClient(cfg)

    # 轻量探测:列模型。服务未启动/连不上会抛异常 → 返回 None
    try:
        client._client.models.list()
    except Exception as e:
        print(f"[跳过丰富化] vllm 服务不可用({cfg.base_url}: {e}),全部沿用原始 prompts")
        return None

    print(f"推理服务: {cfg.base_url} | 模型: {cfg.model or '(未指定)'}")
    return client


def parse_prompts(scene_plans_dir):
    """解析 prompts.txt → [{group, target_idx, instruction}]。

    格式: "Group N" 分隔,其下每行一个目标指令(如 "Move to the rear reception #64")。
    去掉 #ID 后作为原始指令。target_idx 从 0 开始,与子任务排序一一对应。
    """
    path = os.path.join(scene_plans_dir, "prompts.txt")
    if not os.path.exists(path):
        print(f"错误: 找不到 {path}", file=sys.stderr)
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


def find_front_frames(scene_dir, group, target_idx, num_frames):
    """定位 (group, target) 的前视帧并均匀抽样 num_frames 张。

    目录: {scene_dir}/{group}/{exec}/{sub}/images/front/
    同一 group 可能有多个 execution,取第一个含该 target 前视帧的 execution。
    子任务按名称排序,第 target_idx 个对应该目标。返回帧的绝对路径列表(可能为空)。
    """
    group_dir = os.path.join(scene_dir, str(group))
    if not os.path.isdir(group_dir):
        return []

    for exec_name in sorted(os.listdir(group_dir)):
        exec_dir = os.path.join(group_dir, exec_name)
        if not os.path.isdir(exec_dir):
            continue
        subs = sorted(d for d in os.listdir(exec_dir) if os.path.isdir(os.path.join(exec_dir, d)))
        if target_idx >= len(subs):
            continue
        front_dir = os.path.join(exec_dir, subs[target_idx], "images", "front")
        if not os.path.isdir(front_dir):
            continue
        frames = sorted(f for f in os.listdir(front_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if frames:
            return [os.path.join(front_dir, frames[i]) for i in sample_indices(len(frames), num_frames)]
    return []


def sample_indices(n, k):
    """从 [0, n) 均匀抽 k 个下标(含首尾),n<=k 时全取。"""
    if n <= k:
        return list(range(n))
    return [round(i * (n - 1) / (k - 1)) for i in range(k)]


def enrich(scene_dir, num_frames, client):
    """遍历所有 (group, target),抽帧调用 VLM,生成富化指令列表。

    client 为 None(服务不可用)时,全部保留原始指令。
    """
    scene_plans_dir = os.path.join(scene_dir, "scene_plans")
    prompts = parse_prompts(scene_plans_dir)
    print(f"共 {len(prompts)} 条原始指令")

    results = []
    for i, p in enumerate(prompts, 1):
        tag = f"[G{p['group']}T{p['target_idx']}]"

        if client is None:
            enriched = p["instruction"]  # 服务不可用,直接沿用原始
            frames = []
        else:
            frames = find_front_frames(scene_dir, p["group"], p["target_idx"], num_frames)
            if not frames:
                print(f"{tag} 无前视帧,保留原指令")
                enriched = p["instruction"]
            else:
                user_prompt = USER_PROMPT_TEMPLATE.format(instruction=p["instruction"])
                try:
                    enriched = client.chat_with_images(user_prompt, frames, system=SYSTEM_PROMPT).strip()
                    print(f"{tag} ✓ {enriched}")
                except Exception as e:
                    print(f"{tag} ✗ VLM 失败({e}),保留原指令")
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
        if client is not None and i % 5 == 0:
            print(f"进度: {i}/{len(prompts)}")

    return results


def write_enriched_txt(results, scene_plans_dir):
    """把富化结果写成 enriched_prompts.txt(格式同 prompts.txt: "Group N" + 每行一条)。

    供 index_generator.py 优先读取。按 group 分组,组内按 target_idx 排序,
    每行一条富化指令(不带 #ID)。
    """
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


def main():
    parser = argparse.ArgumentParser(description="采集提示词丰富化")
    parser.add_argument("--scene_dir", required=True, help="采集数据场景目录")
    parser.add_argument("--num_frames", type=int, default=3, help="每条指令抽样的前视帧数")
    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    scene_plans_dir = os.path.join(scene_dir, "scene_plans")

    client = make_client()
    results = enrich(scene_dir, args.num_frames, client)

    # 1. 对照留存(JSON): 原始 vs 富化, 逐条含用帧数
    json_path = os.path.join(scene_plans_dir, "enriched_prompts.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n已保存对照: {json_path} ({len(results)} 条)")

    # 2. 供 index 使用(TXT, 格式同 prompts.txt): index_generator 优先读它
    txt_path = write_enriched_txt(results, scene_plans_dir)
    print(f"已保存索引输入: {txt_path}")


if __name__ == "__main__":
    main()
