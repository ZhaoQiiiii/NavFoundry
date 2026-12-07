"""重复候选：SHA-256 查完全相同的文件，pHash 查画面相近的样本。

pHash 来自质检时的等间隔抽帧，用对应抽帧的汉明距离中位数比较。
它不是语义向量去重，也不能判断两个不同剪辑是否属于同一任务。
输出只保留候选配对，不删除原件。当前逐对比较适合小批次，大规模需另加索引。
"""



import numpy as np
from video2data.common.utils.timing import timed


@timed('duplicates.sha_and_phash_pairs')
def duplicates(rows, threshold=8):
    pairs = []
    for i, left in enumerate(rows):
        for right in rows[i+1:]:
            exact = left["source"]["sha256"] == right["source"]["sha256"]
            a, b = left.get("quality", {}).get("hashes", []), right.get("quality", {}).get("hashes", [])
            distances = [(int(x["phash"], 16) ^ int(y["phash"], 16)).bit_count() for x, y in zip(a, b)]
            near = len(distances) >= 4 and float(np.median(distances)) <= threshold
            if exact or near:
                pairs.append(dict(left=left["sample_id"], right=right["sample_id"],
                    type="exact_duplicate" if exact else "near_duplicate_candidate",
                    median_hamming=float(np.median(distances)) if distances else None,
                    action="retain_sources_for_review"))
    return {"execution": "succeeded", "pairs": pairs, "phash_distance": threshold,
            "scope": "temporal_phash_candidate_not_semantic_dedup"}

