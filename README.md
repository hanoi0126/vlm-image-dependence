<div align="center">

# What Keeps Vision-Language Models Looking at the Image?

**ICLR 2027**

Hiroto Osaka · Shohei Taniguchi · Gouki Minegishi<br>
Kai Yamashita · Masahiro Suzuki · Yutaka Matsuo

[![arXiv](https://img.shields.io/badge/arXiv-2607.12815-b31b1b.svg)](https://arxiv.org/abs/2607.12815)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR-red.svg)](https://openreview.net/forum?id=qlG7rCOie2)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging_Face-Dataset-3B4252?logo=huggingface&style=flat)](https://huggingface.co/datasets/Hanoi0126/readout-diagnostics)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## Overview

**What determines how much vision-language models rely on the image during reasoning?**

We systematically investigate image dependence during answer generation
across four controlled comparisons using attention knockout and image KV swapping.

<p align="center">
  <img src="assets/study-design.png" width="100%" alt="Four comparisons of image dependence across response formats, description types, question-time image access, and attribute expression.">
</p>

## Quick Start

We use [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/hanoi0126/vlm-image-dependence.git
cd vlm-image-dependence
uv sync --locked
```

Reproduce the main figures and Table 1 from the released results on CPU.

```bash
make reproduce
```

## Experiments

| Experiment | Paper | Code |
| :--- | :---: | :---: |
| Response Format | Fig. 3 | [link](experiments/response_format/) |
| Description Type | Fig. 4 | [link](experiments/description_type/) |
| Question-Time Image Access | Fig. 5, Table 1 | [link](experiments/question_access/) |
| Attribute Expression | Fig. 6 | [link](experiments/attribute_expression/) |
| Supplementary Experiments | Appendix B, C | [link](experiments/supplementary/) |

For synthetic single-turn counting in Figs. 3 and 4(a), we use the `color_count`
subset of [readout-diagnostics](https://huggingface.co/datasets/Hanoi0126/readout-diagnostics).

See [Experiments](docs/experiments.md) for data preparation, model setup,
and detailed reproduction instructions.

## Citation

If you find our work useful, please consider citing our paper.

```bibtex
@misc{osaka2026keepsvisionlanguagemodelslooking,
  title         = {What Keeps Vision-Language Models Looking at the Image?},
  author        = {Hiroto Osaka and Shohei Taniguchi and Gouki Minegishi
                   and Kai Yamashita and Masahiro Suzuki and Yutaka Matsuo},
  year          = {2026},
  eprint        = {2607.12815},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.12815}
}
```
