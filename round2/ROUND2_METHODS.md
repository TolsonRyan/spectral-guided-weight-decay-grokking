# Round 2 方法与核验

第一轮文件未改写。根目录原计划 A、B 为依据，更新版位于 round2。所有命令在项目根目录以第一轮 .venv 的 Python 运行。使用原 model.py、train.py、evaluate.py 和 alignment.py。环境为 RTX 4060 Laptop，PyTorch 2.11.0+cu128，Python 3.14.7。依赖安装见根 README。每次的 environment.json 含版本、时间、源哈希、可用显存。外部实现参考与第一轮相同，见 PROVENANCE.md。本轮用户提供研究设计和第一轮独立复核结论，OpenAI Codex 编写实验调度、分析、审计、测试和文档，运行本机实验和打包。未另调用 ChatGPT 或外部训练服务。

## 协议

- 单层 226816 参数、113 模加法、全批 AdamW、FP32 参数与 FP64 交叉熵，学习率 0.001、10 步预热（首次零），每 50 步采样含 step 0，每千步存盘。固定实验复用 runs/round1 中 0、1，新增 3、0.3，各种子按此顺序运行，再按条件补 5。原验证 6386 个。固定顺序和设备负载会影响计时。训练时间含采样与保存，不含离线审计。
- 比例实验仅切换 train 模块在当前进程内调用的划分函数。排列与第一轮相同，训练前缀长度为 2553、3830、5107。共同验证使用下标 [5107,10216)，尾部 2553 个测试 ID 不参与评估。空出的前缀样本归 unused。公共验证重跑 30% 仅用于比例比较，不增加独立种子数。共同上限为 51060000 个样本，向下对齐最后一个可用的 50 步观测，截断后重新判事件，见 budget.csv。
- M、G 沿用连续三个点 ≥99% 的首点，在线确认晚 100 步。严格 Grokking 另要求延迟至少 1000 步且 M 至 M+500 全部训练 ≥99%、验证 ≤10%。near_joint 为差距小于 1000 的短间隔，other 为其余成功，censored 为未确认，regressed 为确认后末次未达。dips 统计确认事件起点之后低于阈值的采样点数。排序键为负的确认且末次达标数、平均截断步数、WD，从小到大。未确认仅在排序效用中按 20000 计，G 和延迟留空。无观察到的退化影响边界决定。
- summary.csv 中 shrink_log 为 S=−Σlog(1−ηλ)，P_end=exp(−S)，S_G 和 P_G 同理。它只描述解耦乘法部分。seconds 截止末观测，total_seconds 包含末尾保存。样本仅计训练。分组均值见 conditions.csv 和 budget_conditions.csv。
- 读出映射为去等号后的 readout 转置乘 down，按余数轴 FFT，去直流后正频率功率归一化。signals.csv 记录 K=3/5/8 各自阈值的 first、连续三次的 confirm、G 减各自时刻、确认时验证值和末次覆盖九成功率所需频率数 n90。范数对照从 250 步起检查训练 ≥99% 且范数 ≤50 连续三点。时机诊断按条件留一，用另两个种子的平均 G 作为时钟预测，状态预测为该种子确认步加另两个的平均剩余步数。报告平均绝对误差，只对三次 G 俱全且该信号均先于 G 的条件计算。仅用于探索，不能推断对失败的预测能力。
- 本地审计检查配置、ID、参数量、计量、事件、学习率、收缩、频谱和所有保存点的范数、频谱及训练验证指标。30% 重跑与原始非验证非计时列、完整频谱、每个快照权重做精确比较。audit.csv 为本机记录，replay_exact 仅标记 f30 配对检查，其他组 False 表示不适用。测试见 tests.txt。freeze.json 是本轮启动前的原件哈希。

## 运行和审阅

在根目录执行，使用项目虚拟环境。审阅包只留最终权重，执行以下只读核验即可。CPU 舍入可能造成个别预测不同，完整核验在原 GPU 完成。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m unittest -v test_model round2.test_protocol
& $py -B -m round2.audit --final --cpu
~~~

重绘与汇总用 python -B -m round2.analysis 和 python -B -m round2.charts，会重新写入派生文件，请在副本执行。重训仅在无 round2/runs 的干净副本中执行 python -B -m round2.protocol fixed，先准备第一轮运行。实际首批直接调用 train.py round2/configs/fixed.json --out round2/runs/fixed，随后 python -B -m round2.protocol 续跑决策和比例组。完整 python -B -m round2.audit 需要原始冻结文件和所有中间快照。包内根目录 README 为第一轮说明，勿在审阅包执行其全快照检查或最终测试入口。
