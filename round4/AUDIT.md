# Round 4 审计与贡献记录

## 可复现性结论

按原始 step_000000.pt 文件逐一读取，37/37 的参数内容 SHA-256 等于既有 audit.csv。文件哈希在本轮首次另记，不能把它同内容摘要直接比较。开发 3×4、确认 5×5，八个种子各有一个不同的参数内容哈希。18 对开发、50 对确认逐张量相等。到首个调度差异前，合计 2527 对日志行和相应的完整频谱数组精确相等。这里按配对计数，同一条观测可能多次比较。两个入口分别见 [initial.csv](initial.csv) 和 [prefix.csv](prefix.csv)。

用户转述的独立审阅中，PyTorch 2.10.0+cpu 重新生成初始化无法复现原哈希。独立诊断见 [rng_probe.csv](rng_probe.csv)。同一台机器、同一个 torch 2.11.0+cu128 环境，CPU 原生 AVX2 与显式 AVX2 均 8/8 一致。改用 DEFAULT 后 0/8 一致，每种子有 81428–81827 个标量不同，最大绝对差 2.0862e−7。CPU 调度路径改变足以引起字节差异。未取得审阅机 CPU 指令路径、构建参数及逐张量差异，不能确定该次差异的唯一原因，也未在其 2.10 环境执行新代码。旧 verify.py 保留，兼容入口使用已保存权重，完全跳过重新采样。哈希一致性要求相同文件字节和参数布局。

## 冻结与测试隔离

本地逐项核验结果见 [history.json](history.json)。以下数量相互重叠，不能相加为独立文件数。

|索引|通过 / 总数|
|---|---:|
|Round 2 freeze|196 / 196|
|Round 3 historical|713 / 713|
|Round 3 development lock|13 / 13|
|Round 3 confirmation lock|124 / 124|
|Round 3 review manifest|353 / 353|

前三个审阅 ZIP 摘要与已有记录一致。61 次运行均有 21 份快照，合计 1281 份。61 个末次文件的 SHA 与旧记录吻合，检查了加载、形状、有限值、配置、步号与划分。Round 3 其他中间快照未全部在原有清单中，清点不代表它们逐文件有既往 SHA 可比。保留原轮审计的快照评估结论，第四轮未重新前向所有中间模型。61×401=24461 个日志点复核网格、训练暴露、记忆和泛化事件、非负归一化频谱与前五频功率。37 组共 740000 次更新复核 WD 与累计收缩。61 个参数模型均为 226816 参数的既有实现。训练源文件与环境记录交叉核对。

核对 train.py、round2/protocol.py 和 round3/runner.py 中构造批次与诊断的路径，确认训练和验证使用对应 ID。全部 61 次重建划分后与归档一致，样本全集 12769 个有序对，测试尾部相同且与训练和验证互斥。互换后的有序对可能在另一划分，测试没有做分层筛选。上述证据覆盖归档实现与日志，无法对归档范围外的行为作证明。

- 预测锁 SHA-256 为 `08fa85d4a06838e5fd6b1da4df3622df3e44715c4ecfc8551fb40848d871a20d`。只从六个开发运行计算参数，锁包含源文件与开发日志哈希。评价有留出初始化，但设计晚于第三轮。
- 测试锁 SHA-256 为 `d4c2b4124b8a182607765e5e953527c13a8f6ae25b1254dc6936ff1c2ea5a7c5`。先写锁再打开数据。opened.json 与 closed.json 记录时序。CPU 每模型一个完整前向，25 次。保存原始 FP32 logits、预测、逐例 FP64 CE 与 ID。独立 NumPy 从 ID 计算标签并以稳定 log-sum-exp 核对 63825 行、逐模型和分组表，未重复推理。以上时间和哈希为本地记录，没有外部时间戳签名。
- [29 项单测](tests.txt)全部通过，含 21 项历史检查和 8 项新检查。合成张量用于负例、阈值、损失和统计，不训练模型。原模型梯度测试与标量优化器测试未运行任何训练任务。

## 正式训练计量

|类型|运行|更新|训练样本暴露|循环秒数|单列诊断秒数|
|---|---:|---:|---:|---:|---:|
|Round 1 基线|6|120000|459600000|561.93|未单列|
|Round 2 固定 WD 新增|9|180000|689400000|837.52|未单列|
|Round 2 比例|9|180000|689400000|846.53|未单列|
|Round 3 时钟开发|12|240000|919200000|1120.43|41.04|
|Round 3 配对确认|25|500000|1915000000|2361.24|84.88|
|总计|61|1220000|4672600000|5727.66|已测 125.92|

第一轮的 WD=0、1 在第二轮强度表中复用，只记一次。公共验证的 f30 确实重新运行，计入九次比例训练，但未作为新独立开发种子。所有 61 条路径、种子、配置、划分与末次哈希见 [index.csv](index.csv)。不含试跑。训练用 RTX 4060 Laptop GPU，按 PyTorch 口径峰值分配 131.64 MiB，峰值保留 158 MiB，不含所有驱动占用。已测诊断占第三轮循环约 3.62%，已含在总时间，前两轮无法单独还原。正式循环合计 1 小时 35 分 27.66 秒。第四轮新增训练步和训练样本暴露均为零。

## 文献与外部代码

本轮核对公开索引与根目录文献表，未把查验书目当作复现外部实验。保留 [原阅读记录](../LITERATURE_REVIEW.md) 和 [来源记录](../PROVENANCE.md)。后续引用以正式题名、作者与实际版本为准。

- 两个核心来源为 [Power 等](https://arxiv.org/abs/2201.02177) 和 [Nanda 等](https://arxiv.org/abs/2301.05217)。模型差异及独立划分见 [第一轮方法](../ROUND1_METHODS.md)。优化器依据 [Loshchilov 与 Hutter](https://arxiv.org/abs/1711.05101)。[Xie 等](https://arxiv.org/abs/2011.11152) 的论文题名为 On the Overlooked Pitfalls of Weight Decay and How to Mitigate Them: A Gradient-Norm Perspective，阅读表中 Scheduled Weight Decay 是方法名。[Pandey 的预印本](https://arxiv.org/abs/2607.20552) 和 [Dixon 技术稿](https://www.thirdrail.world/papers/grokking-collapses-v1.pdf) 提供相关先例。未主张首次提出动态 WD。
- 复查题名和来源的扩展条目包括 [Grokfast](https://arxiv.org/abs/2405.20233)、[回路效率](https://arxiv.org/abs/2309.02390)、[Slingshot](https://arxiv.org/abs/2206.04817)、[数值稳定性](https://arxiv.org/abs/2501.04697)、[Clock 与 Pizza](https://arxiv.org/abs/2306.17844)、[批量预算](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1860893/full)、[衰减时钟](https://arxiv.org/abs/2607.23967)、[谱理论](https://arxiv.org/abs/2609.26679)和[范数干预](https://arxiv.org/abs/2606.13753)。各自的模型、干预和频率定义有差别。
- 核对 [作者主仓库](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper) 与[早期仓库 README](https://raw.githubusercontent.com/neelnanda-io/Grokking/dfbd38f7d23e09aaa5e5c9bd0483b69ca533e580/README.md)。本次浏览未能直接重取主仓库固定提交，具体历史提交与许可检查沿用 PROVENANCE.md，未将缺少明确许可当成授权。项目独立实现，不随包分发外部仓库代码、笔记本、预训练权重或库源码。第四轮直接复用本项目的 model、Round 3 更新重放函数和历史诊断。

## AI 与研究贡献边界

用户确定研究问题、分轮方案、控制条件、阈值与停止规则，指定一次性测试对象、禁止继续搜索并转述三轮 ChatGPT 独立审阅结论。ChatGPT 的审阅范围以用户说明为准，未在本机代替审阅者签署结论。OpenAI Codex 在此前轮次参与文献核对、实现、实验执行与记录。本轮由 Codex 在本地编写兼容读取、统计、图表、测试和打包代码，执行核验与一次性测试并整理解释。共同预测时点、回退和最近邻对照、CPU 路径诊断、样本标准差、保留原始 logits 与不做交换分层为本轮实现选择。未虚构任何成员实际工作量、人工复算或签字，个人分工留待团队按事实确认。未发布仓库或撰写论文。
