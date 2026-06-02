#!/bin/bash

WORKSPACE_DIR="$1"
COMM_DIR="$WORKSPACE_DIR/comm"
mkdir -p "$COMM_DIR"

SCENE_SWITCH_FILE="$COMM_DIR/scene_switch.txt"
SCENE_READY_FILE="$COMM_DIR/scene_ready.txt"

# 发送场景切换请求函数
switch_unity_scene() {
    echo "正在请求 Unity 切换场景..."
    rm -rf "$SCENE_SWITCH_FILE"
    rm -rf "$SCENE_READY_FILE"

    local datasets_dir="$1"
    local scene_type="$2"
    local scene_name="$3"
    echo "$datasets_dir|$scene_type|$scene_name" > "$SCENE_SWITCH_FILE"

    if [[ -f "$SCENE_SWITCH_FILE" ]]; then
        echo "成功创建请求文件: $SCENE_SWITCH_FILE"
        return 0
    else
        echo "错误: 创建请求文件失败！"
        return 1
    fi
}


# 等待场景切换完成信号函数
wait_for_scene_switch() {
    echo "等待 Unity 完成场景切换..."

    local timeout=10
    local start_time=$(date +%s)
    
    while [ ! -f "$SCENE_READY_FILE" ]; do
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        
        if [ $elapsed -ge $timeout ]; then
            echo "错误: 场景切换超时！"
            return 1
        fi
        sleep 1
    done
    
    return 0
}


# Unity 窗口激活函数 (保证场景能正常切换)
# 注意: sudo apt install xdotool
activate_unity() {
    local unity_pid=$1
    echo "正在激活 Unity (PID: $unity_pid) ..."
    sleep 1

    WINDOW_ID=$(xdotool search --pid $unity_pid --onlyvisible 2>/dev/null | head -1)
    if [ ! -z "$WINDOW_ID" ]; then
        echo -e "找到 Unity 窗口: $WINDOW_ID"
        xdotool windowactivate $WINDOW_ID 2>/dev/null
        echo -e "Unity 窗口已激活！\n"
        return 0
    fi
    return 1
}
