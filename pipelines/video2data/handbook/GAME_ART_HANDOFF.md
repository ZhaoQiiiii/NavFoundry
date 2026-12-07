# 游戏美术链路交接

日常主要改Prompt和参数，继续用现有接口与脚本。

**改哪里：** 派生 YAML 的 `tasks.game_art_variations`（默认值在 `pipelines/video2data/configs/base.yaml`）。
里面是主体、三种画风，以及外观、背景、天气变化的中英文描述。

**怎么跑：** 在仓库根目录用 `pipelines/video2data/scripts/generation/run_r2v_quality.sh`。

```bash
# SERVICE_PROFILE使用原机已验证的服务配置；NEW_BATCH和NEW_PUBLIC指向新目录。
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh game-prepare --service-profile "$SERVICE_PROFILE" --root "$NEW_BATCH" --public-output "$NEW_PUBLIC"
bash pipelines/video2data/scripts/generation/run_r2v_quality.sh scene-run --profile "$NEW_BATCH/profile.json"
```

流程：MiniMax生成底片 → 取0秒和1.5秒两张图 → 图＋修改Prompt生成整段视频 → Qwen描述成片 → 页面前后对照。
模糊、压缩、噪声、低分辨率四项由本地FFmpeg处理。动作允许重新生成。

已有50条全部完成：38条MiniMax变化、12条后处理、50段Caption。
美术关键帧复看29条达到、10条部分达到、11条未达到；这不是准确率。

- [看已有结果](http://192.168.71.182:8150/game-art50/)
- [原机已完成批次及服务配置](/Users/miles/Documents/Codex/migrated-from-rain-MS-7E30-2026-08-31/projects/Documents-Codex/2026-08-24/1-agent-world-model-2-6-2/work/GameArt50_v2_20261106/profile.json)

接手先读配置和已有案例。新需求另建批次；已有50条不重跑、不覆盖。
凭据使用环境变量或终端交互，不放进Prompt、配置或Git。
逐步启动、恢复及接口细节需要时再查 [R2V_QUALITY.md](R2V_QUALITY.md)。


已有普通素材的批量变化与单命令恢复入口，见 [素材变化自动工作流](ASSET_VARIATIONS.md)。该分支直接读取现有参考视频，不重复生成底片；默认不调用Caption。
