# 服务器 RViz 经 WebRTC 远程交互

服务器运行 ROS、gsplat 和 RViz，本地浏览器显示远程桌面并回传鼠标键盘。第一版仅支持 NVIDIA GPU、Linux x86_64、一个采集任务和一个共享桌面；浏览器不需要 ROS。

## 准备与启动

所有入口从 scripts/ 运行。升级镜像不会改变已运行容器，但下一次 run_collect.sh 会删除并重建同名容器；不要在已有采集任务进行时重新运行采集入口。

```bash
cd scripts
./build_image.sh base --force
# 编译环境尚未准备好时，按项目常规流程运行 build_code.sh 和预处理
cp ../.envs/example_webrtc.env ../.envs/webrtc.env
chmod 600 ../.envs/webrtc.env
```

编辑 .envs/webrtc.env，填写服务器可访问的主机名、非空认证密码和容器内 TLS 证书/私钥路径。项目在容器内为 /workspace/ZeroFoundry，因此放在 .envs 下的证书无需额外挂载。生产环境使用浏览器信任的证书；仅用于首次内网验证时可自行生成证书，并在浏览器信任它。

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 7 \
  -subj '/CN=localhost' \
  -keyout ../.envs/webrtc-key.pem -out ../.envs/webrtc-cert.pem
chmod 600 ../.envs/webrtc-key.pem
```

设置 config.sh 中的数据集和目标场景；仅使用 RViz 时将 UNITY_ENABLED 设置为 False。远程参数支持环境覆盖：

```bash
./run_collect.sh --remote
```

容器创建后启动专用显示和串流，输出 HTTPS 地址。浏览器打开地址、通过 HTTP Basic Auth 登录，即可使用 RViz。若交互终端提示按回车开始采集，确认后启动 ROS；此前桌面可能只有背景。

`--remote` 等价于 `VISUALIZATION_MODE=webrtc`，优先于已有环境中的显示模式；不带参数时继续遵循 config.sh 和环境变量。首次使用仍需完成认证和证书配置。`./run_collect.sh --help` 可查看用法。

## 控制与恢复

```bash
./run_remote.sh status
./run_remote.sh check
./run_remote.sh start
./run_remote.sh stop
```

参数使用 config.sh 的值或相同环境覆盖值。服务运行时修改端口/display 需要先结束采集、stop 旧服务，再按新参数启动。stop 在采集窗口存在时拒绝执行，防止误关闭 RViz 依赖的 X server。服务不健康时先结束采集再恢复，避免重建显示会话中断 RViz。

- 浏览器关闭不停止采集，重新打开地址即可恢复。
- 每组结束会关闭 RViz，下一组再打开；桌面和串流保持运行。
- 采集结束后串流保留，可显式 stop。重启容器后需重新 start。
- 异常断电或强制关闭后，旧 X11 socket/lock 可能残留，start 会拒绝接管。确认没有运行中的任务后，可通过采集入口重建容器，或更换 REMOTE_DISPLAY；不要直接删除不明来源的显示锁。
- 无 TTY 运行时，向 run_collect.sh 发 SIGINT/SIGTERM/HUP 会先将 SIGINT 转发到容器内采集进程组，等待清理；超时后强制结束残余进程。外层分别返回 130/143/143。SIGKILL 无法捕获，仍需人工检查容器内任务。
- 状态、Xauthority 和日志在容器 `/tmp/zero-foundry-remote-<uid>/`，不在会被清空的项目 temp/。
- 查看 `stream.log`、`xserver.log`、`opengl.log`、`encoder.log` 定位问题；日志不包含认证密码。
- 恢复本地：`VISUALIZATION_MODE=local ./run_collect.sh`；关闭 RViz：`VISUALIZATION_MODE=off ./run_collect.sh`。off 不关闭 gsplat 的 CUDA 渲染。

## 配置

| 参数 | 默认值 |
|---|---|
| VISUALIZATION_MODE | local：local / webrtc / off |
| REMOTE_DISPLAY | :99 |
| REMOTE_WIDTH / REMOTE_HEIGHT | 1280 / 720 |
| REMOTE_FPS | 30；只控制串流，不改变采集频率 |
| REMOTE_ENCODER | auto：尝试 NVENC，失败时软件 H.264；nvenc：失败即退出；software：强制 CPU 编码 |
| REMOTE_HTTPS_PORT | 8443/TCP |
| REMOTE_ICE_PORT_MIN / MAX | 50000 / 50100，媒体 UDP |
| REMOTE_ENV_FILE | 项目根目录下 .envs/webrtc.env |

专用 Xvfb 不挂载宿主机 X11；RViz 用 VirtualGL/EGL 在 NVIDIA GPU 上渲染。Selkies 使用独立 Python 3.11 和私有 libxkbcommon，不改 ROS/diffrobot 环境。编码回退不代表没有 GPU 也能跑 RViz：仍需可用的 NVIDIA EGL/OpenGL。

## 网络与浏览器

当前容器使用 host 网络，需要按部署网络放行 HTTPS TCP 端口及配置的媒体 UDP 范围；勿将 ROS 端口作为浏览器访问入口。REMOTE_PUBLIC_HOST 只影响输出的访问地址，不自动配置 ICE 公网候选、NAT、DNS 或证书。

`check` 验证本机 HTTPS 端口可绑定、ICE 范围至少有一个可绑定 UDP 端口；这不能证明服务器防火墙或外网链路可达。

公网 NAT 不能直连时，在 webrtc.env 配置可达的独立 TURN 服务地址、用户名/密码、协议和 TLS 设置。TURN 自身监听端口和中继端口需要单独配置，不能把应用 ICE 端口范围当作 TURN 中继范围。这里不自动部署 TURN。HTTP 反向代理或 SSH 只转发网页端口，并不能保证媒体可达。

使用支持 H.264 的正式 Chrome/Edge/Firefox，并确认浏览器已信任 HTTPS 证书。诊断时检查浏览器 WebRTC 统计中的 framesDecoded 与 candidate pair；ICE connected 但无帧仍属于失败。示例自签名证书需要按实际访问主机名补充 SAN，不能用于正式部署。

## 验收边界

多个浏览器共享桌面，操作会互相影响。RViz 工具发布的话题仍受现有 ROS 订阅关系限制；远程鼠标操作不等于新增无人机控制接口，自动采集时避免发布与 goal sender 竞争的目标。

已验证结果与尚未验证的场景详见 [兼容性报告](remote-desktop-compatibility.md)。目标环境最终验收包括真实场景 RGB/深度、轨迹、占据图、两组切换、浏览器重连、软件编码、TURN 以及持续 10 分钟的资源和采集耗时对照；不承诺固定外网延迟。
