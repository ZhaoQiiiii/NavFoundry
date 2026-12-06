# 数据集与下载资源

外部资源链接汇总，访问权限与可用性以各站点为准。

## 已收集资源

1. [UrbanVideo-Bench](https://hf-mirror.com/datasets/EmbodiedCity/UrbanVideo-Bench)（城市第一人称视频问答 benchmark）
    - ACL'25：5k+ MCQ、1k+ 视频，评测 Video-LLM 的感知、推理与导航能力
2. [DroneMotion-99k](https://hf-mirror.com/datasets/yunzhong-hou/DroneMotion-99k)（真实无人机运镜轨迹）
    - 99k 条相机轨迹与 COLMAP 重建结果，用于相机运动控制；不含原视频 MP4
3. [DL3DV 原始视频](https://hf-mirror.com/datasets/DL3DV/DL3DV-ALL-video)（真实场景多视角视频）
    - 10K 段视频，用于 3D 重建、NeRF/3DGS 与新视角合成；HF 需同意条款
4. [DL3DV 480P 图像及 pose](https://hf-mirror.com/datasets/DL3DV/DL3DV-ALL-480P)（DL3DV 的 480P + pose 版本）
    - 便于直接训练/评估 3D 重建、深度与相机轨迹流程
5. [ADVIO](https://zenodo.org/records/1476931)（真实行人视觉-惯性里程计）
    - iPhone/Pixel/Tango 多传感器与高精度轨迹真值；CC BY-NC 4.0
6. [NAVER Hyundai 百货商场（下载目录）](https://download.europe.naverlabs.com/kapture/)（Kapture 视觉定位数据）
    - 百货商场内多传感器序列，用于视觉定位与三维建图
7. **NAVER COEX**（Kapture 数据，当前地址超时）
    - 含 mapping/test/validation 及 LiDAR-only 包，用于视觉定位与建图
    - https://challenge.naverlabs.com/kapture/coex_1F_release_{mapping,test,validation,mapping_lidar_only}.tar.gz
8. [SpatialVID-HQ](https://hf-mirror.com/datasets/FelixYuan-YF/SpatialVID-HQ)（大规模空间视频）
    - 含相机轨迹与文本标注，面向视频生成、3D 感知与空间智能；CC BY-NC-SA 4.0，需申请
9. [RealEstate10K 视频](https://hf-mirror.com/datasets/Kunho/RealEstate10K-videos)（真实房产视频 + pose）
    - 1 万段室内外视频，常用于新视角合成与轨迹估计；HF 镜像需同意非商业条款
10. [RealEstate10K 官方 pose 包](https://storage.googleapis.com/realestate10k-public-files/RealEstate10K.tar.gz)（相机 pose/内参）
    - 与视频对应的轨迹标注，用于新视角合成与轨迹评估
    - 加速镜像：https://hf-mirror.com/kiwhansong/DFoT/resolve/0959defb4c4fe010f84791d732cc978ad7d49fef/datasets/RealEstate10K.tar.gz
11. [Sekai 真实数据标注及 pose](https://hf-mirror.com/datasets/Lixsp11/Sekai)（Sekai 官方数据集）
    - 5000+ 小时第一人称/无人机视频，含场景、天气、caption 与相机轨迹标注
12. [Sekai 真实步行视频](https://hf-mirror.com/datasets/34data/sekai-real-walking)（Sekai 步行视频镜像）
    - 第一人称连续行走素材，适合世界探索与视频生成
13. **Sekai 真实航拍视频**（真实无人机第一视角）
    - 含相机轨迹/标注，适合无人机视角的世界探索；需要审批权限
    - 权限申请入口：https://huggingface.co/datasets/mvp-lab/yz_data
14. [YouTube 第一人称步行视频｜吉隆坡 SURIA KLCC 商场](https://www.youtube.com/watch?v=eDTr3sW2lrI)
    - 马来西亚吉隆坡商场的第一人称步行实拍；补充真实室内商业场景，无深度/位姿真值
15. [YouTube 第一人称步行视频｜曼谷 ICONSIAM 商场](https://www.youtube.com/watch?v=zR-jnDrgOSM)
    - 泰国曼谷 ICONSIAM 商场第一人称步行实拍；补充真实商业场景，无深度/位姿真值
16. [YouTube 第一人称步行视频｜新加坡樟宜机场及星耀樟宜](https://www.youtube.com/watch?v=HWhvos_KiUA)
    - 新加坡樟宜机场及星耀樟宜第一人称步行实拍；补充大型交通枢纽场景，无深度/位姿真值
17. [YouTube 第一人称步行视频｜东京站地下商场](https://www.youtube.com/watch?v=UfGvoysgln0)
    - 东京站地下商场第一人称步行实拍；补充地下商业街场景，无深度/位姿真值
18. [YouTube 第一人称步行视频｜迪拜购物中心](https://www.youtube.com/watch?v=TPor2wvOdV4)
    - 迪拜购物中心第一人称步行实拍；补充大型室内商业场景，无深度/位姿真值
19. [YouTube 第一人称步行视频｜美国购物中心 Mall of America](https://www.youtube.com/watch?v=YiH_VmHSFos)
    - 美国 Mall of America 第一人称步行实拍；补充大型室内商业场景，无深度/位姿真值
20. [Mid-Air](https://midair.ulg.ac.be/download.html)（低空无人机仿真）
    - 左/右/下 RGB、稠密深度、位姿与状态真值；深度为 range，需转 Z-depth；CC BY-NC-SA 4.0
21. [TartanAir V2](https://tartanair.org/)（合成 SLAM/导航数据）
    - 12 相机 RGB、稠密对齐深度、语义/事件/LiDAR/位姿；数据 CC BY 4.0
22. [M3ED](https://m3ed.io/)（真实多传感器无人机）
    - RGB、事件、LiDAR/IMU 与位姿；depth_gt 为稀疏 LiDAR 投影且对齐左事件相机；CC BY-SA 4.0
23. [AerialMetric](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026)（真实无人机航拍 + 米制深度）
    - 项目页：https://kuieless.github.io/AerialMetric-ECCV2026-page/ · 代码：https://github.com/kuieless/AerialMetric-ECCV2026
    - 数据许可：仅限学术/教育用途，禁止未经授权商用；部分图像来自第三方数据集，原始许可优先