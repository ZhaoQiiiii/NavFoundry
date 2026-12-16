# 架构落地 TODO

> 参考 [new_arch.md](new_arch.md) 与 [distributed.md](distributed.md)。本文只记录缺口与验收方向，不代表已实施。

## 1. 调度与计算

- [ ] **Airflow DAG**：把现有四阶段主链（`register → quality → analysis → vipe`）、终态 `export` 和独立 `verify` 及批次入口封装为 DAG；先确定 Executor（建议 LocalExecutor）、重试/超时、并发池和运行身份，保持 `pipelines/video2data/` 的输入输出合同不变。
- [ ] **Spark 作业**：接入跨样本清洗与统计（质量汇总、批次统计与数据集索引）；明确 driver/executor、分区方式和 Airflow–Spark 父子血缘。

## 2. 存储

- [ ] **S3 适配**：`pipelines/video2data/shared/storage/objects.py` 尚未接入主链，目前只支持 `file://` 和 `tos://`；补 SeaweedFS S3（`s3://`）读写、分片上传、校验与凭据来源。
- [ ] **对象 URI 与本地工作目录映射**：消除处理、预览模块对本地绝对路径的依赖，不能只替换存储地址。

## 3. 数据库

- [ ] **业务 PostgreSQL**：建立样本索引、文件 URI、批次、质量结论、复核意见、发布版本等表；当前 PostgreSQL 仅作为 Marquez 的元数据库。
- [ ] **状态归属**：调度状态归 Airflow，业务状态归业务库，Manifest 固定发布内容，Marquez 只存输入输出血缘。

## 4. 运行与运维

- [ ] **worker 容器化**：CPU/GPU worker 镜像、资源限制与模型环境分发；`pipelines/video2data/scripts/deploy/compose.yaml` 目前只有 PostgreSQL、Marquez 和 nginx。
- [ ] **认证 / RBAC**：复核页面目前只绑定本机 loopback，没有身份认证、权限控制和操作审计。
- [ ] **备份 / 恢复**：PostgreSQL、对象存储和 Filer 元数据的备份与恢复演练。
- [ ] **监控 / 告警 / 日志汇聚**：CPU、GPU、显存、磁盘、模型延迟、失败率、血缘积压；Prometheus/Grafana 为可评估项。

## 5. 版本一致性

- [ ] **Marquez 版本对齐**：`pipelines/video2data/scripts/deploy/compose.yaml` 使用 `marquezproject/marquez:0.50.0`，本地源码为 `0.51.1-6`；确定目标版本并统一镜像、客户端和配置。

## 可选 / 条件性组件

- **Redis / RabbitMQ**：仅在采用 CeleryExecutor 时需要。
- **Prometheus / Grafana**：先完成指标定义，再决定是否部署。
- **Airflow providers**：按实际集成需求用 pip 安装，不需要克隆源码。

## 建议验收顺序

1. 单机闭环（当前已完成四阶段主链、sequence 导出/独立验收、Marquez 血缘与人工复核页面；旧九阶段与旧发布包已退出支持）。
2. 对象存储 S3 + 业务 PostgreSQL + 版本化交接。
3. Airflow 接入。
4. Spark 作业。
5. 监控、备份、访问控制与多机扩展。
