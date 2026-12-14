# 云端短运行资源申请与操作清单

**2026-11-17范围更新：用户拟在新窗口做低价GPU云端入门练习。** 已准备[便宜云GPU练习说明](../docs/handoff/便宜云GPU练习_新窗口任务说明_20261117.md)，当前仅规划，未租卡。优先遵循该文件：2080Ti无原生BF16，不能直接执行现有CUDA脚本；3080Ti12GB有容量风险，24GB且支持BF16的卡更适合真实模型短测。下面K128与旧默认命令保留历史身份，新真实配方应使用[执行协议](light-colpali-execution-protocol.md)的显式LR5e-4／attention-only／K256。不得从本文旧命令误启动旧配置。

**最新优先级：用户要求先完成Light-ColPali配方/完整训练流程核查及阶段一，当前不推进选卡、实例创建或付费运行。** 既有费用授权不作废，但不是绕过配方验收的启动指令。以下资源与命令保留作此前工程短运行方案，不能当作Light-ColPali论文完整配置。

状态：用户于2026-11-16最新消息已授权单张A100 80GB、首次最多2小时、总费用不超过US$10，取代此前“暂不使用付费资源”的选择。用户尚未选平台或创建实例；未租卡、未上传、未启动。本地真实模型两条训练路径已通过短运行；云端任务用于验证目标环境和测量可用 microbatch/吞吐，不能直接等同于完成正式基线。

## 提议资源与费用边界

- 已授权：1 张完整 A100 80GB，Linux x86_64、Python 3.11、PyTorch 2.6.0/CUDA 12.4；建议 16 vCPU、64 GB RAM、100 GB工作盘。当前授权不自动扩展到H100。
- 已授权上限：首次最多 2 小时、总费用不超过 US$10，包含 GPU、磁盘及传输的实际收费；先核实平台订单价。无可核验总价时不启动。不重复询问同一费用授权。
- 本项目既有 2026-11-16 价格笔记记录 A100 PCIe 80GB $2.09/小时、H100 PCIe 80GB $2.89/小时。这是此前公开网页快照，不是实时可订报价。2 小时计算费分别约 $4.18 / $5.78；其他收费另算。不能据本地两步耗时估计正式云训练总价。
- 不自动扩容、多卡、包月、续费或启动整套 52.7 GB 数据训练。正式训练时长在云端短测和数据清单冻结后估计，超出授权前停止。

## 仅传输本任务需要的文件

| 内容 | 本地已测文件字节/范围 |
|---|---|
| 固定基座目录 | 5,867,396,392 字节，revision `30ab955d073de4a91dc5a288e8c97226647e3e5a` |
| 原 v1.3 adapter/processor | 114,579,315 字节，revision `b5c6dd62125326e6f0b540c1f7b36e901cdc0a11` |
| 四图正确性 fixture | 图像 1,008,046 字节及 manifest |
| 训练适配及固定上游源码 | `training/src/`、`run_guard.py`、依赖约束；上游可从固定 commit 重建 |
| 不需要传输 | 旧完整向量缓存、历史 Qdrant、Windows 环境、另一个 layoutpatch 项目 |

基座和 adapter 原目录自带 download-manifest，应在传输后核对。若从 HF 重新下载，仍固定上述 revision；不得改用 main。新依赖和新 checkpoint 留在云工作区独立路径。

## Linux 命令（已准备，尚未在 Linux 执行）

假设仅把本任务上述内容放在 `/workspace/page-retrieval-budget`，保留相对路径。每次使用新的 run ID：

```bash
cd /workspace/page-retrieval-budget
python3.11 -m venv training/.venv-linux
training/.venv-linux/bin/python -m pip install -r training/requirements-smoke.txt --extra-index-url https://download.pytorch.org/whl/cu124
git -C training/upstream/colpali rev-parse HEAD
training/.venv-linux/bin/python -m pip freeze > training/environment-linux-actual.txt
nvidia-smi
training/.venv-linux/bin/python -B training/run_guard.py \
  --record training/runs/upstream-cloud-process-UNIQUE --seconds 900 -- \
  training/.venv-linux/bin/python -u -B training/src/smoke_train.py \
  --mode upstream --device cuda --steps 2 \
  --data training/data/viewer-smoke-e13d3594064836f7fd69fad7e3d2b51065b335c7/manifest.json \
  --output training/runs/upstream-cloud-UNIQUE
```

只有上个命令 exit code 0 且 `report.json` 验收通过，才继续：

```bash
training/.venv-linux/bin/python -B training/run_guard.py \
  --record training/runs/compressed-cloud-process-UNIQUE --seconds 900 -- \
  training/.venv-linux/bin/python -u -B training/src/smoke_train.py \
  --mode compressed --device cuda --steps 8 \
  --data training/data/viewer-smoke-e13d3594064836f7fd69fad7e3d2b51065b335c7/manifest.json \
  --output training/runs/compressed-cloud-UNIQUE
```

上述依赖安装尚无 Linux 实测锁；先做 import 检查并保存完整锁。已验证 Windows 依赖锁不可冒充 Linux 已验证环境。当前短运行工具 microbatch 固定 2；正式草案 microbatch 4 需要目标环境实测和独立驱动支持，不能把累积模拟成更大负例池。

## 停止与验收

任一路径出现 NaN/Inf、没有梯度/更新、冻结参数变化、K 不等于 128、重载超容差或数据身份不符，停止相关任务，保存失败记录。进程硬超时为 900 秒；**终止训练进程不会自动停止实例计费**。

实例开始时记录付费起点，预留结束前 15 分钟导出证据。达到 2 小时或接近费用上限前停止 GPU 实例，核实控制台计费状态；磁盘后续保留费用另核实。平台提供前，无法填写真实停止 API/实例 ID，不能承诺已经设置自动停机。

用户已确认费用上限，但尚未选平台或创建实例。下一步核对平台订单及可用库存；账号注册、登录、支付方式由用户完成，再提供连接配置。不要在文档粘贴密钥，不重复请求既有费用许可。未提供账号/连接属于执行信息缺失，不是费用授权缺失。

### 最新接续约定

实例由使用者自行选择，提供连接信息后按上述费用预算继续配置。本轮 Runpod 价格页请求返回 HTTP 403，未取得新的实时订单价。旧网页价格仍只作历史参考。
