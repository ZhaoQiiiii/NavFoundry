#!/bin/bash

# 本文件只负责校验，不读取认证信息，也不启动服务
validate_remote_config() {
    case "${VISUALIZATION_MODE:-local}" in
        local|webrtc|off) ;;
        *) echo "错误: VISUALIZATION_MODE 必须是 local/webrtc/off" >&2; return 1 ;;
    esac
    case "${REMOTE_ENCODER:-auto}" in
        auto|nvenc|software) ;;
        *) echo "错误: REMOTE_ENCODER 必须是 auto/nvenc/software" >&2; return 1 ;;
    esac
    [[ "${REMOTE_DISPLAY:-:99}" =~ ^:[0-9]+$ ]] || { echo "错误: REMOTE_DISPLAY 格式应为 :99" >&2; return 1; }
    local key value
    for key in REMOTE_WIDTH REMOTE_HEIGHT REMOTE_FPS REMOTE_HTTPS_PORT REMOTE_ICE_PORT_MIN REMOTE_ICE_PORT_MAX; do
        value="${!key:-}"
        [[ "$value" =~ ^[1-9][0-9]{0,4}$ ]] || { echo "错误: $key 必须是正整数" >&2; return 1; }
    done
    (( REMOTE_WIDTH <= 7680 && REMOTE_HEIGHT <= 4320 && REMOTE_FPS <= 120 )) || { echo "错误: 分辨率或帧率超过支持范围" >&2; return 1; }
    (( REMOTE_HTTPS_PORT >= 1024 && REMOTE_HTTPS_PORT <= 65535 && REMOTE_ICE_PORT_MIN >= 1024 && REMOTE_ICE_PORT_MAX <= 65535 && REMOTE_ICE_PORT_MIN <= REMOTE_ICE_PORT_MAX )) || { echo "错误: 远程服务端口范围无效" >&2; return 1; }
}
