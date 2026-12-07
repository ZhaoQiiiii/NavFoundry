# 已接入数据，从原片完整重跑

本次只跑 `video_report.zip` 这批生成视频：18 类任务，每类 20 条，共 360 个不同源文件。SpatialVID、Sekai、内部历史视频和其他数据集暂不处理。此前为 473 条准备的批次已按用户修正停止，其目录只保留未完成记录。

在新目录重新做登记、画质、重复候选、镜头检测与分析范围、轨迹、完整 Caption、语义检查、切片、发布和回查。这批全部使用 Pi3X 重新估计轨迹。预处理只划模型分析范围，标注后才导出切片。事件/动作切分仍未实现。

主线完成后，360 条生成视频追加五路检查。它们读取整段原片；原来的生成 Prompt 不作为物理异常的判断依据。五路输出异常、待看、未检出三份清单，原片不删除。主线 review 包先产生，专项筛选包后产生，两者的执行状态分别记录。

## 服务器启动

```bash
ssh h20-lineage
cd /home/ubuntu/miles-nav360-full-replay-20261029/app
export PIPELINE_PYTHON=/home/ubuntu/miles-video-curation-v1/venv/bin/python
export PYTHONPATH=.:/home/ubuntu/miles-nav360-validation-20261028/monitor-deps
export REPLAY_PLAN=/diff/workspace/miles-nav360-full-replay-20261029/plan.json
# Bash：只在需要调用模型时输入，不回显，不写进文件。
read -r -s -p '模型 API Key: ' PIPELINE_MODEL_API_KEY
export PIPELINE_MODEL_API_KEY
printf '\n'
# 首次新目录准备；本批已准备，不要修改其配置。
bash pipelines/video2data/scripts/pipeline/run_batch.sh prepare --plan "$REPLAY_PLAN"
# 全部后台运行；重复启动会拒绝，退出终端后仍可运行。
bash pipelines/video2data/scripts/pipeline/run_full_replay.sh run --plan "$REPLAY_PLAN" --workers 12 --background
# 查看真实进度，不启动处理。
bash pipelines/video2data/scripts/pipeline/run_full_replay.sh status --plan "$REPLAY_PLAN"
bash pipelines/video2data/scripts/pipeline/run_batch.sh status --plan "$REPLAY_PLAN"
```

主线按数据组依次跑，同组 Caption 最多两个请求，Pi3X 单卡单任务。专项检查全局最多 12 个在途请求；不是每路 12 个，不代表本机 GPU 满载。DeepSeek 是远端共享接口，本机 GPU 用于 Pi3X。

`process/full_replay_state.json` 显示当前组和阶段，`process/full_replay_report.md` / `.json` 随每组完成更新。只有主线独立验收和所有生成专项检查均通过才显示 complete；任何缺失保持 needs_attention。失败组不影响其他独立数据组；恢复会复用本次校验有效的中间态，不覆盖过去的发布。

同一组的十个阶段仍可通过 `run_stage.sh step --config ... --run-id ... --stage ...` 独立启动。不要同时与整批后台任务操作同一运行。阶段名：register、quality、duplicates、analysis、source_pose、vipe（兼容阶段名，实际由配置选择 Pi3X）、qwen（实际 DeepSeek）、semantic_gate、segments、publish。

所有结果保持待人工确认、training_eligible=false。工程验收不等于模型识别准确率。输入元数据不足、轨迹失败、模型报错和没有执行的环节按真实状态保留。

新批次页面：[逐阶段结果](http://192.168.71.182:8144/manual?dataset=going_forward)、[最后输出](http://192.168.71.182:8144/results?dataset=going_forward)。后台未完成时按真实状态显示；五路检查在主线发布之后进入，同页 `/specialists` 届时可查看。原 8140 保留上一轮结果。
