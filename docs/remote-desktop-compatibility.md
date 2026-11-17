# RViz WebRTC 兼容性验证

验证日期：2026-11-17。以下结果来自独立临时容器，不使用现有采集容器、宿主机 X11 socket 或数据集挂载。

## 已验证组合

| 组件 | 版本 / 结果 |
|---|---|
| 原基础镜像 | zero-foundry:latest，sha256:8092e2e861b2b368df98d801126bb54a567f391ef916e588ab524ec0025838e8 |
| 系统 | Ubuntu 20.04.6，glibc 2.31，x86_64 |
| GPU / 驱动 | RTX 4070 Ti SUPER / 580.196.07 |
| X server | Xvfb 1.20.13，独立 display，不挂载宿主机 X11 |
| GPU OpenGL | VirtualGL 3.1.4，vglrun -d egl；NVIDIA OpenGL 4.6 |
| 串流 | Selkies 2.2.1，显式 WebRTC 模式 |
| Python | 单独 CPython 3.11.18，与 diffrobot 无依赖共享 |
| 捕获 | pixelflux 2.2.3；pcmflux 2.2.1 |
| 私有图形库 | libxkbcommon 1.6.0，仅通过串流进程 LD_LIBRARY_PATH 加载 |
| 浏览器验证 | 容器内 Google Chrome 157，通过 Playwright 1.48 驱动 |

下载包的 SHA256 固定在 Dockerfile.base；Python 间接依赖固定在 docker/remote-desktop-requirements.txt。Playwright/Chrome 只用于临时验证，不进入生产镜像。

## 验证证据

- 原镜像没有 Xvfb、Xorg、glxinfo 或 Selkies；不能直接启用远程显示。
- 普通 Xvfb 的 OpenGL renderer 为 llvmpipe，Accelerated=no。
- Xvfb + VirtualGL/EGL 的 renderer 为 NVIDIA GeForce RTX 4070 Ti SUPER，独立 RViz 窗口正常显示。
- FFmpeg 分别完成 NVENC H.264 与 CPU libx264 的 1280×720 三帧编码。
- Selkies HTTPS 未认证请求返回 401，浏览器凭据认证可进入页面。
- 浏览器 RTCPeerConnection.state=connected，ICE=connected；H.264 视频 1280×720，采样时 30fps，15 秒探测解码 299 帧，framesDropped=0。
- 截图确认浏览器显示 RViz 网格、工具栏及左右面板，而非仅收到空桌面。
- 浏览器 mouse.move/click(500,300) 后，服务器 xdotool 查询为 x:500 y:300，确认输入通过 WebRTC data channel 回传。
- 直接媒体连接使用配置的 50000–50100 UDP 范围；没有使用 TURN 或视频 WebSocket 回退。
- 新控制脚本已在 UID 1000 非 root 环境验证依赖检查、VirtualGL/EGL、认证 HTTPS 服务启动。
- 强制软件编码通过 Selkies 实际验证：服务日志为 CPU (x264)，Chrome 解码 298 帧、采样 30fps，鼠标坐标回传正确。
- 控制脚本验证：重复 start 保持原进程；stop 后可立即重启；采集 tmux 窗口存在时 stop 拒绝执行且服务保持健康；缺失配置、非法模式、ICE 范围全被占用均返回非零。
- 隔离的无 TTY 采集替身验证：退出码 0/7/99 保留；宿主机包装脚本收到 SIGTERM 后，容器内采集替身收到 SIGINT、写出清理标记，包装脚本退出 143。

## 遇到的兼容性问题

1. pixelflux 对 focal 系统 libxkbcommon 导入失败，缺少 xkb_utf32_to_keysym。私有编译 1.6.0 后可正常加载，不替换系统库，不升级 glibc。
2. Playwright 最新版不支持 focal；历史 Playwright 所带的开源 Chromium 缺少本次 H.264 解码能力，虽然 ICE connected，但 framesDecoded=0。使用正式 Google Chrome 后收到视频；不能把 ICE connected 当作画面成功。
3. 镜像继承的 localhost:7890 代理在隔离网络内不可用；临时探测显式移除代理后依赖下载成功。
4. Xvfb + VirtualGL 的捕获路径为 XShm，未实现全程 GPU 零拷贝。编码是 NVENC，但画面捕获仍有内存复制开销。

## 最终镜像及真实场景验收

- 新 Dockerfile 完整构建通过，最终镜像 manifest 为 sha256:cf6b472d2fcdaba48ffeff7a5686829955ca20017b511e192dbb2bb6249b3a4e。
- 最终镜像 UID 1000 独立验收容器中，InteriorGS/0001_839920 的 point 两组及 pattern 一组均完成采集，场景退出码 0；finished_point.txt、finished_pattern.txt 写入隔离输出目录，未修改业务数据。
- 最终镜像浏览器采样 45 秒：WebRTC 连接保持 connected，H.264 解码 1189 帧，采样 30fps；覆盖 point 组切换及采集结束后的桌面。
- 实际 ROS 图中确认 RGB、深度、膨胀占据图、轨迹及 odom 话题存在，采集结束后远程桌面保持健康。
- 最终画面复核：RViz 主窗口在 1280×720 桌面内自动最大化，RGB、深度、占据图均可见；浏览器解码 383 帧、采样 30fps，鼠标 (500,300) 在服务器查询匹配。该复核只读真实场景，未写入业务数据。

## 尚未完成的目标环境验收

- 真实任务的持续 10 分钟性能对照。
- 目标服务器驱动差异、无 NVENC 硬件上的自动回退、外网/NAT/TURN 链路。
- 多浏览器共享桌面的控制竞争。

上述未验证项需要如实保留到完成对应验收；已有采集任务运行时不重建其容器，也不复用项目 temp/ 启动额外采集。

参考：[Selkies 2.2.1](https://github.com/selkies-project/selkies/releases/tag/2.2.1)、[VirtualGL 3.1.4](https://github.com/VirtualGL/virtualgl/releases/tag/3.1.4)、[libxkbcommon 1.6.0](https://xkbcommon.org/download/)。
