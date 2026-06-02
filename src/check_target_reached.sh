#!/bin/bash

echo "开始持续监听目标点到达信号..."

while true; do # /target_reached = true
    result=$(rostopic echo -n 1 /target_reached 2>/dev/null | grep "data: ")
    
    if echo "$result" | grep -q "True"; then
        echo "收到目标点到达信号！"
        echo "停止脚本..."
        exit 0
    fi
    
    sleep 0.1
done