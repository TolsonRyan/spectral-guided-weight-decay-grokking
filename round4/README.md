# Round 4 独立复核

最终打包使用 python -B -m round4.deliver。首次干净解压发现原单测读取 configs/pilot.json，初版生成命令遗漏此文件。为保留测试锁，review.py 的初版 package 分支未改动，请勿执行该分支。单独的 deliver.py 从清单补入这份数据和交付文件，重新解压后调用下方审阅入口。此修正仅影响打包。

从压缩包解压后的顶层目录运行，能同时看见 model.py、round2、round3、round4 和 runs。请使用 Python 普通模式，避免 -O。严禁重新训练或重复打开测试集。审阅入口只加载权重、读取历史日志和已存测试输出，单测使用合成输入。

本地为 Windows、Python 3.14.7、PyTorch 2.11.0+cu128、NumPy 2.5.5，环境全表见根目录 requirements.txt。CPU 审阅只需要支持 weights_only、meta 和 assign 的近期 PyTorch 以及 NumPy，重新画图需 Matplotlib。可使用已有 CPU 环境，无需安装 CUDA。未在审阅者的 2.10.0+cpu 实机复测。

```text
python -B -m round4.review
```

此命令核对 MANIFEST.json、37 份初始权重与 68 对前缀、61 组划分日志和频谱、25 份最终权重、锁定的模型清单和保存的测试 logits。随后在内存重建预测、累计衰减、机制与成本表并运行全部单测。原有 round3.verify 的随机初始化比较未更改。以下子命令均为只读。

```text
python -B -m round4.audit
python -B -m round4.final verify
python -B -m unittest test_model round2.test_protocol round3.test_round3 round3.test_metrics round4.test_round4
```

只有完整原工作区具备检查所有历史文件和重新打包的输入。本轮的 freeze、evaluate-once、--record 与 package 为生成阶段入口，复核无需执行。审阅包保留 opened.json 防止重复推理。evidence.npz 首维按 FINAL_EVALUATION_LOCK.json 的 models 顺序，次维对应 ids，最后一维为 114 类。模型与证据校验是文件与统计复核，未第二次前向验证两者映射。

- [结果](ROUND4_RESULTS.md)、[方法](ROUND4_METHODS.md)、[结论锁定稿](CONCLUSIONS.md)、[审计与来源](AUDIT.md)
- [预测锁](PREDICTION_LOCK.json)、[测试锁](FINAL_EVALUATION_LOCK.json)、[逐模型](test_models.csv)、[分组](test_strategies.csv)
- [实验索引](index.csv)、[初始审计](initial.csv)、[轨迹前缀](prefix.csv)、[资源计量](resources.csv)
- [文件清单](MANIFEST.json) 的键为相对路径，值为 SHA-256，排除清单自身。外部 ROUND4_REVIEW.zip.sha256 校验整个 ZIP。前三轮旧索引会引用未重打包的本机文件，审阅以本轮清单为准。
