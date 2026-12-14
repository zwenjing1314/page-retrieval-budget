# Light-ColPali 配方落地与阶段一执行协议

**最新执行结果（2026-11-16）：用户已授权下一步，三个真实模型短运行及Ward256索引导出全部通过。** 新增 [结构化验收报告](runs/recipe-preflight-20261116-01/real-validation-summary.json)。各2步，LoRA梯度/更新、冻结参数、容量与重载检查通过；不等于正式训练或作者严格复现。下面“未执行”是本文件准备时状态，实际执行记录见第8节；不再次运行同名输出。

准备阶段记录（2026-11-16，第1—7节）：当时完成**论文思想基线的配置准备与CPU预检**，未启动训练。后续真实执行见第8节。均不是作者完整配方严格复现或正式训练结果。论文事实保存在 [来源清单](configs/light-colpali-paper-recipe.json)，项目选择保存在 [可执行短运行配置](configs/light-colpali-inspired-stage1.json)，两者不互相覆盖。

## 1. 此次补证据得到了什么

公开读取记录：`sources/lineage-20261116T130728Z/manifest.json`，六个请求均成功，逐文件保存URL、时间和SHA256。

- 固定v1.3模型卡、实际adapter_config与PT-base卡共同支持本地adapter来自`vidore/colpaligemma-3b-pt-448-base`；base卡明确声明它用于确定性LoRA初始化。**不据此推断Light-ColPali作者也从v1.3开始。**
- v1.3同一固定模型卡的标题写3epochs、Version specificity写5epochs，通用Parameters写1epoch，且简介还保留MIX字样。结构化adapter_config支持PT依赖；训练历程文字有冲突，不能择取其中的5epochs当Light-ColPali证据。
- 固定模型卡还指出较新engine移除query换行／前缀。我们保留已检出的0.3.10及对应processor，不自动升级模型或框架来“修复”配方。
- GitHub按`until=2025-06-05T23:59:59Z`返回默认分支提交`b863674eb7eb5653e2cbfb52cce3a92fcf6b73a8`。这只是日期附近的提交，不是作者实验版本；未将其检出或替换现有版本。
- 补读此前观察到的远端提交`97487f8871ff4d5d2284411fe61bdcd2cfe99894`的README与pooler。README定向检索Light-ColPali／Light-ColQwen／论文编号无匹配；pooler仍是二维距离轮廓Ward、floor/maxclust、`.numpy()`与no_grad聚合。只核查这两个文件，不能扩写成“最新全仓库没有作者代码”。
- README的`v0.1.1`复现说明属于原始ColPali论文2407.01449；不能转用为Light-ColPali复现版本。作者专用完整实验仓库仍未确认。

## 2. 当前明确采用的项目适配

用户已允许在作者实现不可确认时复用公共框架并最小适配。当前只准备一个容量，不扩展四组正式训练：

| 项目 | 配置决定 | 身份／理由 |
|---|---|---|
| 初始化 | 已固定PT-base＋ColPali-v1.3 adapter续训 | 项目选择；不是作者初始化结论 |
| 训练参数 | 现有adapter的LM七类投影与custom_text_proj LoRA，r/alpha32，dropout0.1 | 实际adapter配置；作者是否训练projector仍未知 |
| 短运行学习率 | 5e-4 | 采用论文B.2报告值；不沿用历史5e-5 |
| 配对页面 | 相同1024个图像patch，去掉文本提示与特殊token | 两个对照一致；原上游1031输出只作入口验证 |
| 查询 | 原0.3.10输入格式，保留所有attention有效token，含增广token | 与上游掩码一致；替代历史Toolkit ID>=4过滤，不改冻结结果 |
| 压缩容量 | 精确256×128维，即1024patch的因子4 | 选择Table2含有的整数容量；历史128点保留；未选择因子9取整 |
| 聚类 | 原归一化embedding Euclidean Ward，按linkage行精确切K | 项目适配；**不是经确认的作者余弦聚类linkage**，不是公共距离轮廓Ward |
| 梯度 | 离散分组detach；成员均值与再归一化保留计算图 | 仅聚合可微，不声称聚类完全可微 |
| 损失 | 公共ColbertPairwiseCELoss，标准MaxSim、最难同批负例 | 显式选择公共YAML路径；不移植DSE温度0.07 |
| 短运行batch | 单设备microbatch2、累积1，共2样本/更新，1负例/查询 | 仅正确性验证，不声称论文batch256 |
| 短运行其他项 | AdamW、constant LR、warmup0、weight decay0、seed20261116、2步 | 工程选择；相同条件用于完整／压缩两路 |

因子4对齐的是**patch容量比例**，不是作者完整存储／数据／训练配方。FP16裸向量完整页262,144字节，压缩页65,536字节；正式索引还须加必需ID映射、布局等文件，不保留完整向量重排。历史K128裸向量32,768字节不能与新容量混报。

## 3. 环境与执行入口

当前实际验证环境是Windows＋Python3.11.18＋PyTorch2.6.0+cu124＋Transformers4.51.3＋PEFT0.15.2＋Accelerate1.6.0＋Datasets3.5.0。核心版本见`requirements-smoke.txt`，Windows完整锁见`environment-windows-lock.txt`。上游固定`cae32d372ce8ce40363f50283d81760d1e301424`且不修改。

云端后续采用原生Linux环境即可，建议Ubuntu22.04＋Python3.11；Windows本机用于准备与连接，不需要先安装WSL2。该Linux组合是**待安装验证目标**，不是作者报告或已经通过的Linux锁。以后在隔离venv中安装相同核心包与CUDA12.4版Torch，确认宿主NVIDIA驱动兼容后再测；不得把Windows完整freeze原样当Linux锁，不使用不受约束的`pip install -U`。

CPU准备入口不加载编码器权重，不调用`Trainer.train`，不启动GPU任务：

```powershell
& training/.venv/Scripts/python.exe -X utf8 -B training/run_guard.py --record training/runs/recipe-preflight-process-20261116-01 --seconds 120 -- training/.venv/Scripts/python.exe -X utf8 -B training/src/prepare_light_recipe.py --output training/runs/recipe-preflight-20261116-01
```

上述是**已执行命令**，输出目录排他创建，不能照抄重用同名目录。生成的`commands-not-executed.json`是三个真实模型短运行的精确argv和工作目录，**尚未执行**。路径绑定本机；迁到Linux后需在同结构目录重新运行准备入口生成当地路径，不直接执行Windows argv。配置值由准备入口核验，实际短运行仍复用`smoke_train.py`和上游Trainer；它不是全数据正式训练驱动。

## 4. 按顺序验收，不把入口测试当效果结果

1. **上游原路径：**固定模型／数据／LR后使用未改的ContrastiveTrainer。输出含非图像提示token，不能直接拿它和压缩路做质量因果比较。
2. **匹配的完整表示：**通过同一个适配Trainer，关闭压缩，仅保留1024图像patch。查询规则、样本、seed、LR、loss与压缩路相同。
3. **压缩表示：**仅把页面表示替换成原embedding Ward256。其余设置和第二项相同；不复用上一运行产生的adapter作起点。
4. 每项短运行验证有限loss、LoRA梯度及参数更新、冻结参数字节哈希不变、输出容量、BF16 eval上下文一致时保存重载分数atol/rtol各1e-4。记录聚类耗时、进程RSS、CUDA allocated/reserved及总墙钟。先前Ward128和LR5e-5结果仅作历史组件证据，不能替代这次配方验收。
5. 每项外层硬超时900秒；异常有限性／容量／保存重载失败立即以失败状态退出，保留日志，不自动进入下一项。超时仅停止本次子进程，不等于关闭云实例计费。

## 5. 此次CPU实测

`runs/recipe-preflight-20261116-01/report.json`：配置、上游干净提交、adapter元数据、四张fixture图像字节校验通过；真实processor产生1024图像patch、1031总页面token。两条查询attention有效长度33和26，其中各11个token ID小于4；旧过滤会移除这些有效位置。

长查询传入`max_length=50`后长度实际135，确认该参数没有实施截断。因此正式容量测试须覆盖真实长度分布，明确是否新加截断策略；不能按50估显存而默默截掉查询。

合成embedding验证完整输出`2×1024×128`、压缩输出`2×256×128`，有非零patch梯度，排除的页面token梯度为0。实际写出单页FP16文件262,144与65,536字节；这是合成向量组件文件，不是模型导出的索引。

负例探针：4样本整体loss1.02882576，拆两个2样本batch取均值为0.86384332，query梯度最大差0.18634719。它展示梯度累积不等于扩大同批负例池；这些数不是检索效果。进程墙钟26.15秒、未超时，资源采样在对应process目录。没有encoder训练、没有新adapter、没有nDCG。

另执行`check_recipe_routes.py`，结果在`runs/recipe-routes-20261116-01/report.json`，外层命令/资源在`runs/recipe-routes-process-20261116-01/process.json`，8.04秒、退出0、未超时。以合成模型输出直接调用适配Trainer的表示/损失方法，核验完整与压缩query相同、旧默认过滤保持、增广保留、padding排除、公共loss复用及错误输入拒绝。绕过Trainer初始化，没有encoder forward／优化器／重载测试，不能替代后续真实短运行。

## 6. 从短运行到完整训练的剩余步骤

论文明确的5epochs／LR5e-4／r32／alpha32继续作为正式目标。正式训练协议仍不能启动，先完成下列依赖；不用作者未知项无限阻塞工程，但也不以当前2步fixture代替它们。

1. 训练数据revision已锁，原图和可信文档分组清单未齐。补齐文档映射并核验重复关系；官方test500不能直接当独立dev，viewer四图仅用于正确性。全量元数据38个缺失分片保留未知，不在当前慢网络无限重试。
2. 冻结一套训练／开发清单、候选库和qrels，防止同页不同query被当作负例。初始v1.3已有训练历史，所以本数据源的重新划分也不能被称为对初始化模型完全未见；开发只服务本轮续训选择。
3. 分别登记每设备microbatch、累积、world size、样本/更新、实际负例数。**不能预设4×64累积实现论文的256路对比学习。** 是否采用较小负例池的项目适配，或实现真正大负例池，需要同条件完整／压缩容量测量后冻结；目前没有引入GradCache或跨卡gather新模块。
4. 将数据加载、去重采样、epoch数、optimizer/schedule、检索评价和checkpoint选择接入正式训练驱动。仅增加`smoke_train.py --steps`不完成此项。checkpoint只按开发集预定指标选择，精确同分选择较早checkpoint；最终评价集不参与选择。
5. 选择性锁定论文列出的一个可用评价任务及其revision，重编码query和全部候选页，单阶段MaxSim评价nDCG@5。扩展九任务需另行完整协议；MMLongBench候选限制正确PDF。Economics始终是探索材料。
6. 正式结果并列报告论文值、项目实测和协议差异；冻结与微调都用相同新token协议重新评价，不能把历史Economics数字填入新对照。

## 7. 如联系作者，最小澄清清单（仅草拟，未发送）

1. Light-ColPali主表实验的代码commit／环境，以及初始checkpoint是PT、MIX还是已训练ColPali adapter？
2. 语义层次聚类的距离输入、linkage、目标簇数取整、特殊token、均值归一化和梯度实现是什么？
3. batch256如何拆分microbatch／累积／设备数，负例是否跨卡收集，具体loss及硬负例策略是什么？
4. 训练数据revision／样本清单、开发划分、optimizer／schedule／LoRA范围、checkpoint选择能否提供？
5. Table2各评价集revision、qrels与候选库，以及Table3的batch128与B.2的256关系是什么？

当前阶段一状态：来源及配置准备已有新增证据，CPU预检通过；新的真实模型配方、Linux环境、正式数据与评价协议尚未验收。

## 8. 已执行：新配方真实模型验收

2026-11-16，用户明确要求开启下一步。本地RTX3080Ti、Windows、原独立venv中按顺序运行；无付费资源，无训练失败或超时。上游与适配核心源码保持CPU预检时哈希，冻结初始化分别重新加载，没有把上一条微调输出用作下一条起点。

| 路径 | 每页输出 | 更新步数 | 非零梯度且更新的LoRA张量 | 重载最大分数差 | 外层进程墙钟 |
|---|---|---:|---:|---:|---:|
| 原上游路径（含提示token） | 1031×128 | 2 | 254 | 0 | 46.25秒 |
| 匹配完整patch表示 | 1024×128 | 2 | 254 | 0 | 48.48秒 |
| 原embedding Euclidean Ward256 | 256×128 | 2 | 254 | 0 | 54.49秒 |

三路可训练LoRA参数均39,292,928个；每步254张量梯度范数有限且非零，最终254张量均更新。冻结参数训练前后SHA256一致，且三路相同。相同的两个固定查询／页面在eval＋BF16 autocast下保存重载分数完全一致；预登记atol/rtol均1e-4，未放宽。此项没有验证优化器/RNG精确断点续训轨迹。

配对的完整／压缩调用参数除mode/output外一致，四个选定fixture行相同、seed相同。各2步对应四图fixture的一次遍历，日志epoch1.0**不是论文全数据1epoch或5epochs**。loss只用于有限性检查，不进行三路效果排名。

实际执行的入口命令（下级完整argv保存在process.json，排他目录已存在，不能直接重跑）：

```powershell
& training/.venv/Scripts/python.exe -X utf8 -B training/execute_registered_smoke.py upstream
& training/.venv/Scripts/python.exe -X utf8 -B training/execute_registered_smoke.py matched-full
& training/.venv/Scripts/python.exe -X utf8 -B training/execute_registered_smoke.py compressed
```

执行器核查预检输入哈希、上游干净commit和fixture哈希；前一路验收通过才允许下一路。`commands-not-executed.json`保留为启动前的不可变命令快照，新的`*-execution.json`才表示实际状态。对应`*-real/`有invocation、源码快照、Trainer checkpoint、adapter、梯度/更新明细；`*-process/`有完整命令、日志、进程RSS、900秒硬上限记录。全部位于`runs/recipe-preflight-20261116-01/`。

三路PyTorch峰值allocated均13,349,485,568字节（约12.433GiB），超过标称12GiB显存；Windows/WDDM下不解释为纯驻留容量，也不能用它承诺12GB正式训练。reserved完整路13,822,328,832字节、压缩路13,841,203,200字节。压缩发生在编码器之后，不能以四倍页面索引压缩推导训练显存四倍下降。进程树RSS峰值分别8,198,709,248／8,435,392,512／6,350,675,968字节；这是2秒间隔采样值。

Ward256训练/固定分数检查共有8次页面聚类，传输＋linkage＋切树累计0.3930秒；其Trainer训练时间4.1925秒。小样本、缓存热状态与加载/哈希/保存成本不构成吞吐基准，不外推正式训练时长。

保存后的Ward256 adapter另行重载，四页真实导出到`runs/ward256-index-export-20261116-01/`：`pages.fp16`262,144字节、`page-id-map.json`456字节、`layout.json`235字节，共**262,835字节**。每页裸向量65,536字节；布局注明attention-only查询和原embedding Ward，不保存全向量重排。这里测的是三个必需flat索引文件的逻辑长度，不是数据库、文件系统分配空间或包含编码器的整套部署体积。导出过程22.19秒且未超时，完整命令见同名process目录。

训练日志中的自动禁用use_cache、慢processor提示、PEFT离线未找到远端base配置提示均保留；使用本地固定base、词表未主动修改且保存重载检查通过。没有安装/升级环境、没有改上游或冻结模型目录。

**当前结论：已登记的本地适配配方通过工程验收。** 下一项转为第6节的正式数据/负例/检索评价与选模协议；作者原始初始化和聚类实现仍未确认，Linux与目标云设备也未验证。正式训练门槛保持未通过，候选评分尚未开始。
