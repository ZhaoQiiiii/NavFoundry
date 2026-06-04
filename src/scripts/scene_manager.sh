#!/bin/bash

# 参数配置
TRAJ_SAVE_DIR="$HOME/projects/GSSIMV1/data" # 场景采集数据保存目录

# SAVE_SCENES_DIR="$TRAJ_SAVE_DIR/InteriorGS_0001_0200"  # 单一类型场景采集数据保存目录
# SAVE_SCENES_DIR="$TRAJ_SAVE_DIR/InteriorGS_0201_0400"  
# SAVE_SCENES_DIR="$TRAJ_SAVE_DIR/InteriorGS_0401_0600"
SAVE_SCENES_DIR="$TRAJ_SAVE_DIR/InteriorGS_0601_0800"  
# SAVE_SCENES_DIR="$TRAJ_SAVE_DIR/InteriorGS_0801_1000" 

UPLOAD_SCENES_DIR="$HOME/projects/InteriorGS_collect/uploads"  # 待上传场景保存目录
FINISHED_SCENES_LOG="$TRAJ_SAVE_DIR/finished_scenes.txt" # 采集完毕场景记录日志


# 1. 检查数据采集情况
# python3 scene_manager.py scan $SAVE_SCENES_DIR
# python3 scene_manager.py scan $UPLOAD_SCENES_DIR


# 2. 仅更新记录日志
# python3 scene_manager.py update $SAVE_SCENES_DIR $FINISHED_SCENES_LOG


# 3. 移动场景文件夹 + 更新记录日志
python3 scene_manager.py move $SAVE_SCENES_DIR $UPLOAD_SCENES_DIR $FINISHED_SCENES_LOG
