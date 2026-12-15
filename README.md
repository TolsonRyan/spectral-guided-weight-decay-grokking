# Spectral-Guided Weight Decay for Grokking

**Sheng Tao · NYU Tandon School of Engineering · Deep Learning, Fall 2026**

[Course report](report/report.pdf) · [Executed notebook](analysis.ipynb) · [Reproduction guide](REPRODUCE.md) · [61-run index](round4/index.csv) · [Model files](round3/runs/confirm) · [Sources and contributions](SOURCES.md)

Can a Fourier progress signal tell us **when to apply weight decay**? A one-layer Transformer learns addition modulo 113. After it memorizes the training pairs, its readout increasingly concentrates power on a few frequencies. The experiment moves one fixed decay pulse across training to test whether acting on this signal beats a clock tuned on separate initializations.

**The answer depends on the budget.** SGWD reaches sustained 99% validation accuracy 360 updates earlier on average than the clock (4.41%, median 750, three wins and two losses). All five pairs use more cumulative decay by arrival. Strong constant decay is much faster here.

![Update differences, decay differences and matched targets](round4/decay.png)

## Results at a glance

The first three columns summarize the five paired confirmation seeds 10–14. G is the first observation of three consecutive validation accuracies at least 99%, observed every 50 updates. All 25 models met this criterion. Test metrics refer only to the checkpoint at update 20,000.

| Policy | Mean G | Strict grokking | Mean test accuracy | Mean test CE |
|---|---:|---:|---:|---:|
| Constant-1 | 8,980 | 4/5 | 100% | 9.0320e−5 |
| Constant-5 | 1,430 | 3/5 | 100% | 1.8395e−6 |
| Time-Guided | 8,170 | 4/5 | 99.9843% | 5.0076e−4 |
| Norm-Guided | 8,330 | 4/5 | 100% | 5.0873e−6 |
| SGWD | 7,810 | 4/5 | 100% | 6.8079e−6 |

- **Fixed controls.** The [decay and coverage studies](round2/conditions.csv) retain censored runs. WD 5 won the finite search. The [shared exposure cap](round2/budget.csv) gives a second comparison for training coverage.
- **Timing.** [Development results](round3/results/dev/runs.csv) selected update 250 out of four times. The [confirmation design](round3/confirmation_lock.json) then fixed the five arms. SGWD waits until the current readout's top five frequencies account for at least 40% of non-DC power and training accuracy reaches 99% for three consecutive observations. The three schedules share 2,000 updates at WD 1.999 followed by 2,000 at zero, otherwise WD 1. Only Constant-5 has a different terminal decay budget.
- **Limits.** [Seed 11 waited too long and seed 13 lost its lead](round4/failures.png). The [paired results](round3/results/confirm/pairs.csv) cover only five initializations on one split. The [post hoc forecasts](round4/forecast_summary.csv) look better under WD 1 than WD 5. At [common decision times](round4/landmark_summary.csv) there is little consistent evidence of a unique spectral advantage.
- **Mechanism.** [Trajectories](round4/trajectories.csv) and [validation projections](round4/functional.csv) show strong dependence on a few output frequencies. The random deletions match frequency count, not energy. Internal circuitry remains unresolved.
- **Final test.** The [lock](round4/FINAL_EVALUATION_LOCK.json) covers every model, the protocol and conclusions. [One model](round4/test_models.csv) missed two pairs. The other 24 were perfect. No held-out predictions were used to tune a schedule or measure speed.

## Start with the read-only audit

Clone the repository normally. The models and cached logits are ordinary Git files. No external dataset, Git LFS, GPU or sign-in is needed for review.

~~~sh
git clone https://github.com/TolsonRyan/spectral-guided-weight-decay-grokking.git
cd spectral-guided-weight-decay-grokking
python -m venv .venv
# Activate the environment, e.g. source .venv/bin/activate on Linux or macOS
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install numpy torch
python -B -m round4.review
~~~

Use a recent CPU-compatible PyTorch build. See the [tested versions and optional training instructions](REPRODUCE.md). The default audit validates 575 file hashes, 37 initial states, 68 within-seed pairs, 61 runs, 25 final states and all 63,825 stored score vectors. It recomputes 14 tables and runs 29 tests without training or repeating held-out inference.

## Evidence map

| Question | Files |
|---|---|
| How does the model learn? | [Transformer, splits and events](model.py) · [Training](train.py) · [Policy](round3/schedule.py) · [Runner](round3/runner.py) |
| Where are the raw traces? | [Baseline](runs/round1) · [Fixed WD and coverage](round2/runs) · [Timing development](round3/runs/dev) · [Confirmation](round3/runs/confirm) |
| How were pairs validated? | [Initial hashes](round4/initial.csv) · [Pre-intervention equality](round4/prefix.csv) · [Audit](round4/audit.py) |
| What supports each figure? | [Vector figure generator](report/figures.py) · [Templates](alignment.py) · [Ablation](evaluate.py) · [Matched targets](round4/matched.csv) |
| How can I verify test scores? | [Archived logits](round4/evidence.npz) · [Recomputation](round4/final.py) · [Strategy statistics](round4/test_strategies.csv) |
| What did this cost? | [Runtime and memory](round4/resources.csv) · [Report and source](report) |

The 61 formal loops used 1,220,000 optimizer updates and 4,672,600,000 training-example exposures in 5,727.66 seconds on an RTX 4060 Laptop GPU (8 GB). Peak allocated/reserved memory was 131.64/158 MiB. The 125.92 diagnostic seconds measured separately in the 37 timing runs are already included. Earlier diagnostic time was not isolated.

The report, guide and notebook are in English. Some original research records are in Chinese and retain their original bytes for hash verification. The project is a course investigation, with no claim of AAAI publication.
