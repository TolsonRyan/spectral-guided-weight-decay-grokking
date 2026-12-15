# Sources, authorship and rights

Sheng Tao set the problem, controlled comparisons, evaluation constraints and stopping rules for the NYU Tandon Deep Learning course project. OpenAI Codex assisted with literature checks, code, execution, analysis, the English report, notebook and delivery checks. ChatGPT assisted with methodological review and independent review of the archived evidence. The reported external review verified the original initial weights and recomputed test scores from stored logits without retraining or new test inference. These activities do not imply a separate manual implementation or independent hand calculation by the author.

## Method references

- [Power et al. (2022)](https://arxiv.org/abs/2201.02177) introduced the small algorithmic-task setting for delayed generalization.
- [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) informed the architecture, modular task, Fourier measurements and mechanistic comparisons. [Zhong et al. (2023)](https://arxiv.org/abs/2306.17844) explain why periodicity alone does not specify a unique algorithm.
- [Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101) describe decoupled weight decay. [Varma et al. (2023)](https://arxiv.org/abs/2309.02390) discuss circuit efficiency.
- [Xie et al. (2023)](https://arxiv.org/abs/2011.11152) adjust decay by gradient norm. [Pandey (2026), CvAdamW](https://arxiv.org/abs/2607.20552) uses a memorization gate and attention statistics. [Lee et al. (2024), Grokfast](https://arxiv.org/abs/2405.20233) amplify slow gradients. This study makes no claim to have invented feedback-based decay.
- [BibTeX](report/references.bib) contains the paper references. [Original literature notes](LITERATURE_REVIEW.md) and [provenance](PROVENANCE.md) retain the historical review.

## Code and distribution

The implementation was written for this project. The [reference implementation](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/tree/23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1) and [earlier repository](https://github.com/neelnanda-io/Grokking/tree/dfbd38f7d23e09aaa5e5c9bd0483b69ca533e580) informed choices about shapes, initialization, optimization, precision and analysis. No explicit reuse license was found in the versions examined. No external research repository code, notebook, model weights or course handout is included. The [implementation comparison](ROUND1_METHODS.md) records differences. All ordered pairs are generated mathematically. All released checkpoints and logits come from this project.

The [AAAI formatting files](report/TEMPLATE_SOURCE.md) are unchanged and retain their notices. Dependencies remain under their own terms and are installed separately. No additional open-source license has been granted for the original project files. Public availability supports inspection and course assessment. Contact the author about further reuse.
