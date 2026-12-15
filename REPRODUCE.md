# Reproducing the study

Work at the top of a normal clone. All commands below use that working directory. Use Python without optimization so verification assertions are active. The Git attributes retain each file's stored line endings on every OS. The [manifest](round4/MANIFEST.json) covers the original review payload, excluding itself. Newly authored release files are outside that historical manifest.

## A. Verify the archive without training

Python 3.14.7, NumPy 2.5.5 and PyTorch 2.11.0+cu128 were used for the final local review. CPU review does not need NVIDIA drivers. Use a compatible wheel for your platform, for example on Linux or Windows in a fresh environment with supported Python.

~~~sh
python -m pip install numpy
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -B -m round4.review
~~~

The combined command runs all 29 tests, reads raw model tensors on CPU and recomputes the paper's supporting analyses. It does not evaluate a new test batch. For narrower checks use any one of the following.

~~~sh
python -B -m round4.audit
python -B -m round4.final verify
python -B -m unittest -v test_model round2.test_protocol round3.test_round3 round3.test_metrics round4.test_round4
python -B reproduce.py
~~~

The last command checks the training plan and splits only. The historical scripts are preserved for inspection. Do not invoke old freeze, packaging, final-test or evaluate-once modes for review. In particular, the historical round3 verifier tries to regenerate random initializations and requires files outside this public subset in some modes. Use the round4 entry point instead.

### Interactive analysis

[analysis.ipynb](analysis.ipynb) includes actual outputs. To rebuild it in a separate Python 3.11 environment without installing PyTorch, run the following from the root.

~~~sh
python -m pip install -r requirements-notebook.txt
python -B execute_notebook.py
~~~

The fresh notebook appears in `build/analysis.ipynb`. Execution uses the same interpreter as the launcher. The notebook reads CSV, NPY and NPZ files and checks all original manifest hashes. It never calls a model. To compile the paper see [template and build notes](report/TEMPLATE_SOURCE.md).

## B. Locate models and observations

- [All 25 final and matching initial files](round3/runs/confirm) follow `s{seed}_{arm}/step_020000.pt` and `step_000000.pt`. The [12 additional initial states](round3/runs/dev) follow `s{seed}_Time-Guided_{time}/step_000000.pt`. Use the GitHub raw download button, a clone or the [full source archive](https://github.com/TolsonRyan/spectral-guided-weight-decay-grokking/archive/refs/heads/main.zip). Example downloads are [seed 10 SGWD final](https://raw.githubusercontent.com/TolsonRyan/spectral-guided-weight-decay-grokking/main/round3/runs/confirm/s10_SGWD/step_020000.pt) and its [initialization](https://raw.githubusercontent.com/TolsonRyan/spectral-guided-weight-decay-grokking/main/round3/runs/confirm/s10_SGWD/step_000000.pt).
- Each run in [the index](round4/index.csv) has config, environment, split, summary, metrics and spectral data. Its 401 rows cover 0 to 20,000. The spectrum array has shape (401, 2, 56), with axes for time, embedding/readout and positive frequencies. Scheduled-study runs also provide 20,000 rows of learning rate, WD, S and exp(−S) in updates.npy. A zero WD keeps S constant while gradients continue to update parameters.
- Generate data from the [ordered IDs](model.py). The p=113 task has 12,769 pairs, token 113 denotes equals, and the label is (a+b) mod 113. Python Random(0) fixes the shuffle. Standard sizes are 3,830 / 6,386 / 2,553. The [coverage protocol](round2/protocol.py) uses nested training sizes 2,553 / 3,830 / 5,107 and 5,109 common validation IDs. Tail test IDs stay fixed.
- The [test tensor archive](round4/evidence.npz) uses model order from the [evaluation lock](round4/FINAL_EVALUATION_LOCK.json). The logits shape is (25, 2553, 114). The other keys are ids, pred and ce. The verifier recomputes labels, predictions and stable FP64 log-sum-exp from stored FP32 scores. This is a score audit, not a new checkpoint-to-logit forward pass.
- Validation events are first points in sustained three-sample windows. Online confirmation comes 100 updates later. A missing event is blank. Only the capped utility charges 20,000 for a miss. See [paired sensitivity](round3/results/confirm/pairs.csv), [development budgets](round2/budget.csv), [prediction lock](round4/PREDICTION_LOCK.json) and [analysis code](round4/analysis.py).

## C. Optional new training in a separate directory

This section documents how a researcher could reconstruct the experiments. **It is unnecessary for archive review.** The release did not execute any new training. A fresh run cannot recreate historical timestamps or necessarily match original tensor hashes. The other 36 final models and intermediate snapshots are omitted to avoid redundant binaries. To generate new counterparts use the exact path from the index or the full plan below.

The original environment was Windows 11, Python 3.14.7, CUDA runtime 12.8, PyTorch 2.11.0+cu128 and one 8 GB RTX 4060 Laptop GPU. Install the pinned dependencies in a dedicated environment with a matching NVIDIA driver and nvidia-smi available. The original environment is captured by [requirements.txt](requirements.txt) and the per-run environment files.

~~~sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
python -B reproduce.py --run runs/round1/s0_wd1
~~~

These next two commands explicitly opt into training. Each requires a new output directory outside the checkout. They write new model snapshots every 1,000 updates including initialization, validation-only diagnostics and event summaries. Use one command for a single run or the other for all 61.

~~~sh
python -B reproduce.py --train --run runs/round1/s0_wd1 --out ../baseline-replay
python -B reproduce.py --train --run all --out ../full-replay
~~~

The wrapper uses the original [fixed training function](train.py) with the original or common split and [scheduled training function](round3/runner.py) with its original policy. It reads the archived run configs directly, preserving the chosen 250-step clock and thresholds. Historical development and confirmation locks describe the original selection process. New runs implement the fixed protocol, without new selection, test inference or a claim of fresh confirmation. The raw baseline CLI is `python -B train.py configs/round1.json --out ../new-baseline-group` for all six baseline runs. Do not direct new results into this checkout.

## Reproducibility boundary

The same seed need not regenerate the same bytes across PyTorch builds and CPU instruction paths. Regeneration differed in a separate PyTorch 2.10.0+cpu review. Changing CPU dispatch locally also changed hashes for all eight seeds. The exact cross-machine cause is unknown. Use saved initial weights for byte-level pairing evidence. File SHA-256 and the ordered little-endian FP32 parameter hash are different quantities. The 37 saved states match their original content hashes. All same-seed pairs agree before the first differing update. Repeating optimization on different hardware need not give identical crossing times.

The historical manifests reference local-only review ZIPs, pilot files and other snapshots. The public review command checks the packaged evidence, not those omitted files. Do not use `--record` or the historical packaging entry points on this subset.
