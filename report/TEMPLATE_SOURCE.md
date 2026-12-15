# Building the course report

[The PDF](report.pdf) uses the official AAAI 2026 author kit in draft mode for a course assignment. It does not denote acceptance by AAAI. The style and bibliography files match the Git objects used for [Project 1](https://github.com/TolsonRyan/cifar10-resnet-architecture-challenge/tree/main/report) and [Project 2](https://github.com/TolsonRyan/arithmetic-reasoning-lora-grpo/tree/main/report).

| File | Git blob SHA-1 |
|---|---|
| aaai2026.sty | 989b761198b6d142da3372a06e032fd8979972e3 |
| aaai2026.bst | bc73330ee79240ca69f8bd439f2230e46b555250 |

Original template rights and notices remain in effect. The bibliography style includes its LaTeX Project Public License notice. No template edits were made.

All four vector figures are included. From the repository root with Tectonic 0.17 and its TeX bundle available, run the following. The first build may require network access to fetch packages.

~~~sh
python -c "from pathlib import Path; Path('build').mkdir(exist_ok=True)"
tectonic -X compile --keep-logs --outdir build report/main.tex
~~~

The result is `build/main.pdf`. The released file is named report.pdf. Rebuilding can change PDF timestamps and binary hashes. To regenerate the plots separately run `python -B report/figures.py` with NumPy and Matplotlib. This rewrites only the four figure PDFs using archived observations. No training, new inference or fitting to test results is involved.
