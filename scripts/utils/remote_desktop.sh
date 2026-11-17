#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
STATE="/tmp/zero-foundry-remote-$(id -u)"
ACTION="${1:-status}"
case "$ACTION" in start|stop|status|check) ;; *) echo "用法: remote_desktop.sh start|stop|status|check" >&2; exit 2 ;; esac
fail() { echo "错误: $*" >&2; exit 1; }

# 状态目录不能使用采集流程会删除的项目 temp/，也不跟随外部符号链接
[[ ! -L "$STATE" ]] || fail "状态目录不能是符号链接"
umask 077
mkdir -p "$STATE"
[[ -O "$STATE" ]] || fail "状态目录不属于当前用户"
chmod 700 "$STATE"
exec 9>"$STATE/control.lock"
flock -w 10 9 || fail "另一个远程桌面控制操作正在运行"

alive() {
    local name="$1" pid stamp current stat
    [[ -f "$STATE/$name.pid" ]] || return 1
    read -r pid stamp < "$STATE/$name.pid"
    [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
    stat=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1
    current=$(awk '{print $22}' <<< "$stat")
    [[ "$current" == "$stamp" ]] && kill -0 "$pid" 2>/dev/null && \
        [[ "$(awk '{print $3}' <<< "$stat")" != Z ]]
}

health() {
    alive xserver && alive wm && alive stream && \
        DISPLAY="$REMOTE_DISPLAY" XAUTHORITY="$STATE/Xauthority" xdpyinfo >/dev/null 2>&1 && \
        /opt/remote-desktop/bin/python - "$REMOTE_HTTPS_PORT" <<'PY'
import ssl, sys, urllib.request, urllib.error
try:
    # 禁止代理：就绪探测只访问本容器服务；401 表示认证边界已经就绪
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    opener.open('https://127.0.0.1:' + sys.argv[1] + '/', timeout=2)
except urllib.error.HTTPError as e:
    sys.exit(0 if e.code == 401 else 1)
except Exception:
    sys.exit(1)
else:
    sys.exit(1)
PY
}

stop_owned() {
    local name pid stamp count
    for name in stream wm xserver; do
        if alive "$name"; then
            read -r pid stamp < "$STATE/$name.pid"
            kill -TERM -- "-$pid" 2>/dev/null || true
            for count in {1..30}; do alive "$name" || break; sleep 0.1; done
            if alive "$name"; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
        fi
        rm -f "$STATE/$name.pid"
    done
}

launch() {
    local name="$1" pid
    shift
    # 关闭控制锁，独立会话不随 docker exec 退出；每组采集不会关闭这些进程
    setsid "$@" >"$STATE/$name.log" 2>&1 < /dev/null 9>&- &
    pid=$!
    [[ -r "/proc/$pid/stat" ]] || fail "$name 启动失败，查看 $STATE/$name.log"
    printf '%s %s\n' "$pid" "$(awk '{print $22}' "/proc/$pid/stat")" > "$STATE/$name.pid"
}

case "$ACTION" in
    status)
        if health; then echo "远程桌面健康: display=$REMOTE_DISPLAY HTTPS=$REMOTE_HTTPS_PORT 日志=$STATE"; exit 0; fi
        echo "远程桌面停止或不健康，日志=$STATE" >&2; exit 1 ;;
    stop)
        if tmux list-windows -t zero-foundry -F '#{window_name}' 2>/dev/null | grep -qE '^(GCOPTER|Rviz|Data Saver)$'; then
            fail "采集仍在运行，请先结束采集再停止显示服务"
        fi
        stop_owned; echo "远程桌面已停止"; exit 0 ;;
esac

for bin in Xvfb xauth xdpyinfo glxinfo openbox setsid openssl; do command -v "$bin" >/dev/null || fail "缺少 $bin，请重建 base 镜像"; done
[[ -x /opt/remote-desktop/bin/selkies && -x /opt/VirtualGL/bin/vglrun ]] || fail "缺少串流依赖，请重建 base 镜像"
export LD_LIBRARY_PATH="/opt/remote-native/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
/opt/remote-desktop/bin/python -c 'import pixelflux, pcmflux' || fail "图形捕获依赖无法加载"
case "$REMOTE_ENV_FILE" in /*) ;; *) REMOTE_ENV_FILE="$ROOT_DIR/$REMOTE_ENV_FILE" ;; esac
[[ -f "$REMOTE_ENV_FILE" && -r "$REMOTE_ENV_FILE" ]] || fail "缺少远程配置 $REMOTE_ENV_FILE，参见 .envs/example_webrtc.env"
# 配置文件是用户管理的 shell 赋值文件；不得将内容写入日志
set -a
source "$REMOTE_ENV_FILE"
set +a
[[ -n "${REMOTE_PUBLIC_HOST:-}" && -n "${SELKIES_BASIC_AUTH_USER:-}" && -n "${SELKIES_BASIC_AUTH_PASSWORD:-}" ]] || fail "必须设置服务器地址和认证用户名/密码"
[[ -r "${SELKIES_HTTPS_CERT:-}" && -r "${SELKIES_HTTPS_KEY:-}" ]] || fail "TLS 证书或私钥不可读"
openssl x509 -in "$SELKIES_HTTPS_CERT" -noout -checkend 0 >/dev/null || fail "TLS 证书无效或已过期"
openssl pkey -in "$SELKIES_HTTPS_KEY" -noout -passin pass: >/dev/null 2>&1 || fail "TLS 私钥无效或需要交互口令"
if health; then echo "远程桌面已运行: https://$REMOTE_PUBLIC_HOST:$REMOTE_HTTPS_PORT"; exit 0; fi
if [[ "$ACTION" == start ]]; then stop_owned; fi
/opt/remote-desktop/bin/python - "$REMOTE_HTTPS_PORT" "$REMOTE_ICE_PORT_MIN" "$REMOTE_ICE_PORT_MAX" <<'PY'
import socket, sys
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(('0.0.0.0', int(sys.argv[1])))
    except OSError as e:
        sys.exit('HTTPS 端口不可用: ' + str(e))
available = 0
for port in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        try:
            udp.bind(('0.0.0.0', port))
            available += 1
        except OSError:
            pass
if not available:
    sys.exit('ICE UDP 端口范围已全部占用')
PY
if [[ -e "/tmp/.X11-unix/X${REMOTE_DISPLAY#:}" || -e "/tmp/.X${REMOTE_DISPLAY#:}-lock" ]]; then
    fail "显示号 $REMOTE_DISPLAY 已占用，拒绝删除其他服务的 socket/lock"
fi
ENCODER_CPU=false
case "$REMOTE_ENCODER" in
    software) ENCODER_CPU=true ;;
    auto|nvenc)
        if ! ffmpeg -hide_banner -loglevel error -f lavfi -i color=size=1280x720:rate=30 -frames:v 3 -c:v h264_nvenc -f null - >"$STATE/encoder.log" 2>&1; then
            [[ "$REMOTE_ENCODER" != nvenc ]] || fail "NVENC 不可用，详见 $STATE/encoder.log"
            ENCODER_CPU=true
        fi ;;
esac
if [[ "$ACTION" == check ]]; then
    echo "依赖、配置及端口检查通过；软件编码=$ENCODER_CPU；完整图形就绪检查在 start 时执行"
    exit 0
fi

STARTED=false
trap 'if [[ "$STARTED" != true ]]; then stop_owned; fi' EXIT
export DISPLAY="$REMOTE_DISPLAY" XAUTHORITY="$STATE/Xauthority"
touch "$XAUTHORITY"
xauth -f "$XAUTHORITY" add "$DISPLAY" . "$(openssl rand -hex 16)"
launch xserver Xvfb "$DISPLAY" -screen 0 "${REMOTE_WIDTH}x${REMOTE_HEIGHT}x24" -nolisten tcp -auth "$XAUTHORITY"
for count in {1..50}; do xdpyinfo >/dev/null 2>&1 && break; sleep 0.1; done
xdpyinfo >/dev/null 2>&1 || fail "X11 启动失败，详见 $STATE/xserver.log"
/opt/VirtualGL/bin/vglrun -d egl glxinfo -B > "$STATE/opengl.log" 2>&1 || fail "VirtualGL/EGL 不可用，详见 $STATE/opengl.log"
grep -q 'OpenGL vendor string: NVIDIA' "$STATE/opengl.log" || fail "未检测到 NVIDIA OpenGL 渲染器"
# 保留默认窗口管理快捷键，仅让 RViz 主窗口适配远程分辨率
/opt/remote-desktop/bin/python - "$STATE/openbox.xml" <<'PY'
import sys, xml.etree.ElementTree as ET
ns = 'http://openbox.org/3.4/rc'
ET.register_namespace('', ns)
tree = ET.parse('/etc/xdg/openbox/rc.xml')
apps = tree.getroot().find('{' + ns + '}applications')
if apps is None:
    apps = ET.SubElement(tree.getroot(), '{' + ns + '}applications')
app = ET.SubElement(apps, '{' + ns + '}application', {'class': 'rviz', 'type': 'normal'})
ET.SubElement(app, '{' + ns + '}maximized').text = 'yes'
tree.write(sys.argv[1], encoding='utf-8', xml_declaration=True)
PY
launch wm openbox --config-file "$STATE/openbox.xml"
# 强制安全参数，避免凭据文件或继承环境关闭认证/切换视频传输
launch stream /opt/remote-desktop/bin/selkies \
    --addr 0.0.0.0 --port "$REMOTE_HTTPS_PORT" --mode webrtc --enable-dual-mode false \
    --enable-https true --https-cert "$SELKIES_HTTPS_CERT" --https-key "$SELKIES_HTTPS_KEY" \
    --enable-basic-auth true --basic-auth-user "$SELKIES_BASIC_AUTH_USER" \
    --encoder h264enc --use-cpu "$ENCODER_CPU" --framerate "$REMOTE_FPS" \
    --manual-width "$REMOTE_WIDTH" --manual-height "$REMOTE_HEIGHT" \
    --webrtc-port-range "$REMOTE_ICE_PORT_MIN-$REMOTE_ICE_PORT_MAX" \
    --audio-enabled false --microphone-enabled false --gamepad-enabled false \
    --webcam-enabled false --printing-enabled false --second-screen false \
    --file-transfers '' --command-enabled false --enable-clipboard false --js-socket-path "$STATE"
for count in {1..60}; do
    if health; then STARTED=true; break; fi
    alive stream || fail "WebRTC 启动失败，详见 $STATE/stream.log"
    sleep 0.5
done
[[ "$STARTED" == true ]] || fail "WebRTC 就绪超时，详见 $STATE/stream.log"
echo "远程桌面已就绪: https://$REMOTE_PUBLIC_HOST:$REMOTE_HTTPS_PORT 软件编码=$ENCODER_CPU 日志=$STATE"
