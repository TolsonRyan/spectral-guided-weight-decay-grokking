"""One-shot preregistration step. Requires a complete and audited development set."""
from .design import ROOT,CFG,BASE,once,manifest,now,load,sha,configuration,check,entries
from .metrics import summarize


def freeze():
    assert not (ROOT/"runs/confirm").exists()
    check(load(ROOT/"development_lock.json")["sources"])
    check(load(ROOT/"historical.json"))
    dev=ROOT/"results/dev"
    audit=load(dev/"verified.json")
    assert audit["all_passed"] and audit["snapshots"]==252 and audit["runs"]==12
    tests=(ROOT/"tests.txt").read_text(encoding="utf8")
    assert tests.strip().endswith("OK") and "Ran 16 tests" in tests
    ranked=summarize("dev")
    winner=ranked[0]["time_step"]
    cfg=CFG/"confirm.json"
    once(cfg,configuration("confirm",winner))
    paths=BASE+list(ROOT.glob("*.py"))+[cfg,CFG/"dev.json",ROOT/"development_lock.json",
          ROOT/"tests.txt",ROOT/"historical.json",*dev.glob("*.*")]
    for path,c in entries("dev"):
        paths.extend(p for p in path.glob("*.*") if p.suffix!=".pt" or p.name=="step_020000.pt")
    hashes=manifest(paths)
    utc=now()
    design=ROOT/"CONFIRMATION_DESIGN.md"
    with design.open("x",encoding="utf8",newline="\n") as f:
        f.write(f"""# Round 3 确认设计冻结

冻结时间 {utc}。配置文件 configs/confirm.json，SHA-256 为 {sha(cfg)}。

## 时间策略

仅用种子 0–2 开发，各时刻 3 次。排序依次为确认 99% 且末次仍达标的数量降序、平均截断到达步数升序、时刻升序。保持到末次以末次达到为准，另报告期间回落。胜出时刻 **{winner}**，第 {winner+1} 次更新开始。下表按排名列出。

|确认时刻|末次保持数|平均 T|
|---:|---:|---:|
""")
        for v in ranked:
            f.write(f'|{v["time_step"]}|{v["retained"]}|{v["mean_T"]:.3f}|\n')
        f.write("""
## 设计与停止规则

原始 30% 训练划分，3,830 训练、6,386 验证。测试只核对 ID。全新初始化 10–14，各自配对五臂，按配置的循环拉丁方顺序串行，每臂在每个顺位出现一次。各组固定 20,000 步，无早停。相同模型、优化器、精度、每 50 步诊断、每 1,000 步快照与事后拟合。确认前完成开发、审计和测试。25 次完成即停，不筛选运行或继续搜索。

Constant-1 和 Constant-5 全程固定。Time-Guided 只看开发胜出步数。Norm-Guided 从第 250 步起连续三点训练准确率 ≥99% 且全参数 L2 ≤50。SGWD 要求最近三个采样点训练准确率均 ≥99%，且每点当前读出前五频功率占比均 ≥40%。不回填、不使用验证或未来信息。最晚在 16,000 确认，未触发和晚触发维持 1 并单列。三臂仅在确认后下一步开始用 1.999 两千步，再用零两千步，恢复 1，Adam 状态和学习率连续。验证已达标也不改变策略。只有 Constant-5 不等累计量。

## 估计目标

G 为连续三个验证采样点 ≥99% 的首点，另报孤立首次越阈、第三个点的在线确认时间及 95% 敏感性。M 同理用训练 99%。延迟 G−M，缺任一则为空。原严格 Grokking 规则不变。确认后任一观测低于阈值算回落，另报末点是否保持。触发时验证 ≥95% 标为已接近或达到，标记在 G 或在线确认之后才触发者。仅作事后解释。

主对比为 SGWD 减 Time-Guided 的配对 T，T=min(G,20000)，缺失仅在该效用量取上限。负差有利于 SGWD。报告原值、平均和中位差、胜负平、删一均值和中位数。次要对比为 SGWD 减 Constant-1、Constant-5、Norm-Guided。分别报告 G、M、延迟、成功、末次保持、样本、墙钟和诊断开销。若保持率降低或仅 M 推迟则不据延迟宣称加速。五对只作描述，不把平局当等效检验。

记录每次更新的 η、λ、S=−Σ log(1−ηλ)、P=exp(−S)。核验触发、G、增强末、窗口末及终点，S 的终点绝对偏差容许 1e−9。分析余弦拟合和频率消融仅作关联证据。按更新数、样本数和累计收缩量绘图。

## 执行与分析源码 SHA-256

""")
        for path,h in hashes.items():
            if path.endswith(".py"):
                f.write(f"- {path}  {h}\n")
    hashes[design.as_posix()]=sha(design)
    once(ROOT/"confirmation_lock.json",dict(utc=utc,winner=winner,ranked=ranked,sources=hashes))
    print("Locked",utc,winner,sha(cfg))


if __name__=="__main__":
    freeze()
