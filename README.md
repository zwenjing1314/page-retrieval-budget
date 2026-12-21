# 预算约束下的页面检索

| 想找的内容 | 入口 |
|---|---|
| 页面检索实验 | [源码](src) · [核验入口](src/verify.py) · [核验配置](configs/verification.json) · [论文与实验说明](docs/论文实现仓库/README.md) · [实验登记表](docs/论文实现仓库/实验/页面检索实验登记表_20261220.md) |
| 本机研究记录 | [项目进度、可比成绩与下一轮对照](docs/论文与实验笔记/README.md#项目进度与实验入口) · [当前开发](docs/开发中枢/当前开发.md) |
| 当前合并实现 | [Ward 实现](training/src/compression.py) |
| 既有 Toolkit 流程、结果和速度/体积证据 | [本页早期结果表](#当前结果与收尾工作) |

以下为 Toolkit 复现的历史记录。

本项目独立于旧 layoutpatch“证据区域排序”工作。
当前阶段是整理页面检索压缩方法、实现与研究问题；已有流程复现和池化对照保留，尚未提出或验证自己的新算法。

2026-11-15更新：用户计划使用云端A100/H100，允许编码器微调。本地12GB显存不再作为首要选型限制，索引字节预算仍保留。本轮仅调整计划，未购买资源或启动训练。

研究范围已允许专门训练的压缩模型和完整向量重排，同存储预算仍需包含所有部署所需表示。本阶段只核查和整理，不自动开展新实验。

以后讨论和新表格使用描述性方法名；旧路径和冻结报告保留溯源。

## 当前进度

2026-11-10：按用户最新要求完成方法与实现整理。指定目录的三份PDF对应Token Pooling的两个版本及Visual RAG Toolkit；定向补查ConstBERT、CRISP、Light-ColPali/Light-ColQwen2和OmniColPress，区分论文定义、作者代码/权重和本机实验。新研究问题聚焦同存储预算的检索质量，以及残余错误是否存在共同模式；不预设所有方法具有同一种排序缺陷。未运行新实验，未更换环境或模型。

2026-11-10：按2026论文定义的原128维归一化embedding Euclidean Ward实验已完成K=34与K=128两个预定点（各452页/232题，单阶段仅压缩表示）。NDCG@5分别0.452948、0.484920；K34相对旧ColPali-engine组件的小幅提高不构成稳定优越证据。论文定义、当前PyLate及旧组件的算法差异已分别记录；本阶段完成后停止。

2026-11-10：34 向量预算的论文顺序/K-means 视觉适配对照已保存部分结果。顺序方法及 K-means seed 0、1 完成全库评价；预登记 seed 2 在 corpus 258 出现空簇，依规则停止，未替换种子或修改算法。这不是三种子完整验收。

2026-11-10：已完成固定 top256 的层次池化预筛与完整 MaxSim 重排实验（全 452 页、232 题）。

P0 环境与模型/数据准备已完成，依据本轮人工执行反馈及保留记录登记：
独立 Conda 环境、GPU 版 PyTorch、Toolkit 依赖、Qdrant 服务、
Economics 数据和固定模型文件已完成准备及对应检查。

P1 正确性与工程诊断已通过，原始证据及历史失败记录保留。

P2 已完成：Economics 全部452页、232题、3628条qrels；
全量编码缓存，以及完整向量单阶段、Toolkit空间池化两阶段、Toolkit空间池化单阶段的正式评价均通过，三种流程复用同一编码缓存。

P3 已完成缓存查询预热与三轮轮换测速、实际 collection 存储验收、环境/源码/证据冻结。
Economics 子集上的ColPali-engine层次池化对照、逐题分析、代表案例和语言配对分析也已完成；当前交付材料已整理。

## 已完成复现的范围与验收依据

以下描述已有复现与对照，验收依据为[复现执行计划与验收标准](复现执行计划与验收标准.md)及各阶段明确授权；该文件保留根目录原路径。其冻结模型、免训练等边界不自动约束新研究选型，后续实验按各自的研究范围执行。

- 模型：ColPali-v1.3，冻结推理，不训练。
- 数据：ViDoRe v2 Economics 完整 452 页、232 个问题、3628 条 qrels。
- 完整向量单阶段检索：使用每页1024个向量。
- Toolkit空间池化预筛＋完整向量重排：legacy Conv1d窗口3表示筛top256，再以完整向量重排。
- Toolkit空间池化单阶段检索：独立索引仅保存该池化的34个代表。
- ColPali-engine层次池化单阶段检索：使用组件现有的34向量/页表示，是实现对照，不能代称2026论文定义。
- 论文定义Ward池化单阶段检索：原128维归一化embedding上的Euclidean Ward，已完成K=34和K=128。
- 返回top100，使用精确搜索；复用同一套编码缓存与输入规则。

完整向量与Toolkit空间池化两阶段是Economics子任务上的流程复现；
Toolkit空间池化压缩专用索引是存储研究所需的工程扩展，不称为新方法或论文主表完整复现。
上述复现阶段不换模型、不扩展数据集、不搜索参数，不以涨分或四倍加速为通过条件；后续实验仍需独立明确范围。

## 当前环境与源码

只使用一个专用 Conda 环境：

```powershell
conda activate page-retrieval-budget
```

| 组件 | 当前选定版本 |
|---|---|
| Python | 3.11.x |
| PyTorch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |
| colpali-engine | 0.3.10，提交 cae32d372ce8ce40363f50283d81760d1e301424 |
| transformers / peft | 4.51.3 / 0.15.2 |
| accelerate / datasets | 1.6.0 / 3.5.0 |
| Qdrant Server / Client | 1.14.1 / 1.14.2 |

这是本机逐步验证的候选组合，不是作者公布的完整冻结环境。
具体包清单和镜像身份见 P0 记录。

作者源码以普通文件直接纳入本项目 Git 仓库，不使用子模块。
原始上游身份见 [toolkit-upstream.txt](./toolkit-repro/toolkit-upstream.txt)；
后续适配通过外层仓库的 diff 和提交历史记录。作者 LICENSE 保留。

作者源码位于 [toolkit-repro/visual-rag-toolkit](toolkit-repro/visual-rag-toolkit)，
固定提交为 `262e01575bd8d9599a98466dce6d12b88f45ea16`，
以 editable 方式安装。

约束文件：
[核心依赖 v1](toolkit-repro/core-constraints-v1.txt)、
[含 Qdrant 客户端的 v2](toolkit-repro/core-constraints-v2.txt)。

## 模型与数据位置

以下路径均相对于项目根目录；目录名包含固定 revision。

| 内容 | 路径 |
|---|---|
| Adapter 与 processor | [ColPali-v1.3](toolkit-repro/models/colpali-v1.3-b5c6dd62125326e6f0b540c1f7b36e901cdc0a11) |
| 基座 | [ColPaliGemma base](toolkit-repro/models/colpaligemma-3b-pt-448-base-30ab955d073de4a91dc5a288e8c97226647e3e5a) |
| 数据 | [Economics](toolkit-repro/data/economics_reports_v2-76fe40166ba07b1bf50457f5c6057cacdd045f10) |

各下载目录中的 `download-manifest.json` 保存文件身份和校验记录。
数据包含 corpus、queries、qrels、docs 四个配置，均使用 test split。
真实 doc-id 保留；不能用 corpus-id 推造物理页码。

Adapter 原始配置中的基座 revision 为 null。
P1 加载必须显式绑定已下载的固定基座，不能只固定 adapter 或自动使用远端默认版本。
原始 snapshot 保持不修改。

## Qdrant 服务与适配

- 地址：http://127.0.0.1:16333
- 专用容器：`prb-qdrant-1141`
- 专用 Docker volume：`prb-qdrant-1141-data`
- 镜像：`qdrant/qdrant:v1.14.1`，实际 digest 见部署记录。
- 合成检查已覆盖连接、多向量 MaxSim、FP16 配置读回和 Prefetch 接口。

参数适配：计划中的 `full_scan_threshold=0` 被该版本拒绝，
P0 测试改为允许的最小值 10，并记录原因。
通过 `m=0`、`indexing_threshold=0` 和查询 `exact=True` 保持无 HNSW、精确检索目标。
各正式collection均须逐个读回验收，不能沿用测试通过结论。

## P0 记录入口

- [依赖安装与环境快照](toolkit-repro/records/p0-dependencies-20261106-194720)
- [Qdrant 合成检查](toolkit-repro/records/p0-qdrant-20261106-210049-ad8d2e)
- [Qdrant 部署、镜像身份与环境快照](toolkit-repro/records/p0-qdrant-deployment-20261106-210150)
- [Economics 数据完整性检查](toolkit-repro/records/p0-data-20261106-211941-03b34e)
- 模型与数据各自目录内的 `download-manifest.json`

上述为阶段记录，后续发生依赖或代码变化时保存新记录，不覆盖旧记录。
P0 数据检查已覆盖数量、唯一 ID、标签映射、query 0 和全部图像解码；
尚不代表 Toolkit loader 或正式索引已保留全部数据。

## 当前结果与收尾工作

| 方法（早期冻结结果） | NDCG@5 | NDCG@10 | Recall@100 | 纯检索QPS | 实际分配空间/MiB |
|---|---:|---:|---:|---:|---:|
| 完整向量单阶段检索 | 0.506842 | 0.500232 | 0.900260 | 43.147 | 158.707 |
| Toolkit空间池化预筛＋完整向量重排 | 0.507407 | 0.500263 | 0.902038 | 52.178 | 167.438 |
| Toolkit空间池化单阶段检索 | 0.380404 | 0.387956 | 0.831576 | 142.906 | 11.262 |
| ColPali-engine层次池化单阶段检索 | 0.445912 | 0.450247 | 0.870817 | — | — |

QPS来自缓存查询预热后的三轮轮换测量，并发为1，不含查询编码。
存储为运行中的Linux文件系统分配空间，包含collection数据库开销；
不等同于文件长度、裸向量字节或Windows Docker虚拟磁盘大小。

- [完整向量单阶段评价](toolkit-repro/records/p2-formal-a-20261107-012250-612a76/report.json)
- [Toolkit空间池化两阶段评价](toolkit-repro/records/p2-formal-b-20261107-013537-34e55b/report.json)
- [Toolkit空间池化单阶段评价](toolkit-repro/records/p2-formal-c-20261107-014210-68a2ce/report.json)
- [三轮测速](toolkit-repro/records/p3-search-timing-20261107-014826-ca6af3/report.json)
- [实际存储](toolkit-repro/records/p3-storage-20261107-015532-76c94e/report.json)

当前收尾：核对测量限制，整理环境快照、结果报告和交接清单。

records为本机证据目录，未随Git提交时，上述链接仅在本机可用。

## 复现资产

模型、数据、作者源码、独立Conda环境、Qdrant volume和历史records保留原位置。
旧layoutpatch的代码、环境、模型、缓存与实验记录保持隔离。
