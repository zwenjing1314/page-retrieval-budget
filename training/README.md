# 压缩感知训练工作区

2026-12-04 起的接续见[工程复核、Ward128 开发基线与候选诊断](../docs/handoff/压缩感知训练_20261204续接.md)。该记录使用原始分片、独立训练输出与实际 flat 索引。下方日期较早的状态按原实验范围阅读。

**最新：真实模型新配方验收已通过（2026-11-16）。** 原上游／匹配1024patch／Ward256各2步，254个LoRA张量均有梯度且更新，冻结参数不变，重载分数差均0；四页压缩flat索引262,835字节。见[执行协议第8节](light-colpali-execution-protocol.md)及[验收JSON](runs/recipe-preflight-20261116-01/real-validation-summary.json)。下一项是正式数据、负例、检索评价与选模协议；没有正式nDCG结果，没有付费资源或作者严格复现结论。以下“未执行”描述此前准备状态。

**2026-11-16续接更新：**已完成模型卡/较新固定源码的定向补查，新增[阶段一执行协议](light-colpali-execution-protocol.md)和[显式适配配方](configs/light-colpali-inspired-stage1.json)。新配方为v1.3续训、完整1024patch对照／原embedding Ward256、attention有效query、LR5e-4；仅CPU预检通过，真实模型三条命令尚未执行。历史Ward128结果和默认入口保留。正式训练、Linux与检索评价仍未验收，不能称作者严格复现。

**当前优先任务（用户2026-11-16校正）：先核清Light-ColPali论文实验配方和完整训练流程，再验收阶段一；暂不推进选卡或云端启动。** 从[论文配方核查第7—11节](../docs/论文与实验笔记/Light-ColPali_论文基准与最小训练对照.md)及[结构化来源清单](configs/light-colpali-paper-recipe.json)接续。此前v1.3＋Ward128结果是工程适配检查，未确认等同于作者Light-ColPali实验；数据划分也不是唯一未决项。

2026-11-16：已完成公共 ColPali 入口核查、独立环境、小型原始 CLI 检查，以及真实 ColPali-v1.3 的原路径和 Ward128 压缩路径短运行。**尚未完成正式训练基线或候选方法评价。**

- [阶段报告](../docs/research/压缩感知微调第一阶段_入口核查与短运行报告.md)
- [续接记录](../docs/handoff/压缩感知微调_执行续接记录_20261116.md)
- [历史Ward128适配草案](configs/maxsim-ward128-draft.json)：保留供工程溯源，不是Light-ColPali论文配方，当前不据此启动正式训练。
- [云端资源申请与命令](cloud-runbook.md)：未采购、未启动云任务。

## 来源与隔离

上游为 `https://github.com/illuin-tech/colpali`，MIT，检出 `cae32d372ce8ce40363f50283d81760d1e301424`（0.3.10）。选择它是为了保持已核实的 ColPali-v1.3 / Transformers 4.51.3 接口；没有确认它是 Light-ColPali 作者实验提交。实时检查的远端 HEAD 为 `97487f8871ff4d5d2284411fe61bdcd2cfe99894`，未直接升级到最新接口。

`upstream/colpali` 是显式忽略的嵌套 checkout，不随父项目作为普通文件提交。上游源码未修改；适配在 `src/`。复建方式：

```powershell
git clone --filter=blob:none --no-checkout https://github.com/illuin-tech/colpali.git training/upstream/colpali
git -C training/upstream/colpali checkout --detach cae32d372ce8ce40363f50283d81760d1e301424
```

本机 Python 为 `training/.venv/Scripts/python.exe`。venv 复用现有 Python 3.11.18 解释器，`include-system-site-packages=false`；依赖来自独立 site-packages。为避免重复下载约 2.4 GiB 的 wheel，PyTorch 2.6.0+cu124 从原环境复制为独立文件，12,963 个文件逐一 SHA256 核对通过，见 `torch-copy-provenance.json`；原环境未写入。其余依赖由 uv 在新环境安装。完整清单见 `environment-windows-lock.txt`，核心约束见 `requirements-smoke.txt`。这不是已验证的 Linux 环境锁。

## 已执行与复核入口

所有运行目录排他创建，不能重用旧输出名。以下是已执行命令的对应入口；重跑须更换运行 ID。

```powershell
& training/.venv/Scripts/python.exe -X utf8 -B training/src/check_upstream_cli.py training/runs/upstream-cli-tiny-20261116-01
& training/.venv/Scripts/python.exe -X utf8 -B training/src/check_components.py training/runs/ward-components-20261116-01
& training/.venv/Scripts/python.exe -X utf8 -B training/src/smoke_train.py --tiny --mode upstream --output training/runs/upstream-gradient-tiny-20261116-01
& training/.venv/Scripts/python.exe -X utf8 -B training/src/smoke_train.py --tiny --mode compressed --output training/runs/compressed-gradient-tiny-20261116-01
```

真实模型的确切命令、超时和进程资源记录：

- `runs/upstream-real-local-process-20261116-02/process.json`，对应 `runs/upstream-real-local-20261116-02/report.json`。
- `runs/compressed-real-local-process-20261116-01/process.json`，对应 `runs/compressed-real-local-20261116-01/report.json`。
- `runs/flat-index-export-process-20261116-01/process.json`，对应 `runs/flat-index-export-20261116-01/report.json`。

每个真实训练目录内有 `invocation.json`、源码副本与 SHA256、梯度/更新明细、冻结参数摘要、adapter、processor 和 Trainer checkpoint。`run_guard.py` 保存日志、PID、RSS，达到硬超时才终止本次子进程；不会管理云平台计费。

## 数据身份

官方候选训练源 `vidore/colpali_train_set` 固定 revision `e13d3594064836f7fd69fad7e3d2b51065b335c7`。元数据为 118,195 train / 500 test，文件总量 52,705,427,788 字节；不是论文完整配方已经对齐。

短运行仅使用前四条 train 记录的官方 viewer JPEG assets，URL 绑定同一 revision，合计 1,008,046 字节。它们不是原 parquet 图像字节的严格副本，不能用于正式结果复现。清单及 SHA256 在 `data/viewer-smoke-.../manifest.json`。首个完整分片下载因速度慢被主动停止，`.part` 保留且从未被作为完整数据加载。

`audit_data_metadata.py` / `audit_all_metadata.py` 通过 HTTP Range 只读文本列，检查页面、查询及部分可识别文档重合。它们不能证明跨 ID 图像无重复，也不能替代外部评价重合核验。

## 适配边界

- 页面只取 `input_id == image_token_index` 的 1024 个 patch；查询取 `attention_mask & (input_id>=4)`，沿用已登记 Toolkit 过滤规则。
- Ward 在 FP32 重新归一化的原 128 维 embedding 上计算 Euclidean linkage；离散树脱离计算图，按树行顺序精确切成 K=128。组内均值及再归一化保留梯度。
- 评分与损失使用上游 `ColbertPairwiseCELoss`，仅当前 microbatch 的最难负例；没有跨 batch/跨卡收集，没有额外候选评分。
- 压缩路径覆盖训练和 validation-loss 入口；真正检索评价需独立全库编码与评分，目前未完成。
- `smoke_train.py` 是正确性工具，只选四条记录，不是正式训练驱动。不能把增加它的 steps 当作完成正式基线。
- 上游 CLI 的 Windows `cp` 配置复制失败已记录；本地适配直接使用 Python 保存配置，没有改上游。

`sources/`、`data/`、`runs/`、环境及缓存均在本工作区忽略，不覆盖 `toolkit-repro` 冻结证据。父项目原有 `docs` 忽略规则仍保留；阶段文档目前是本机文件，未自动提交或推送。
