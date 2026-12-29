# ACoT-VLA 中文源码导读与交互式文档 | Chinese Code Guide

[![arXiv](https://img.shields.io/badge/arXiv-2601.11404-b31b1b.svg)](https://arxiv.org/abs/2601.11404v2)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Paper-yellow.svg)](https://huggingface.co/papers/2601.11404)

本仓库基于 [AgibotTech/ACoT-VLA](https://github.com/AgibotTech/ACoT-VLA) 官方实现，新增面向中文读者的源码导读与交互式文档站，帮助读者理解视觉-语言-动作（VLA）模型的代码结构、数据流、动作推理和训练/推理流程。

**Project scope:** A Chinese source-code guide and interactive documentation site built around the upstream ACoT-VLA implementation. The original research, model architecture, training implementation and reported benchmark results belong to the upstream authors. This repository's additions focus on documentation and documentation engineering.

## 项目入口 | Project links

- [GitHub Pages 文档地址（在线状态待核验）](https://v34288154-eng.github.io/ACoT-VLA/)
- [文档源码](docs-site/) · [上游代码](https://github.com/AgibotTech/ACoT-VLA) · [原论文](https://arxiv.org/abs/2601.11404v2)

## 本仓库的新增工作 | Repository contributions

| 模块 | 已有实现 / 可核对证据 |
| --- | --- |
| VLA 源码导读 | [系统架构](docs-site/docs/architecture.md)、[数据管线](docs-site/docs/data.md)、[EAR/IAR 模型](docs-site/docs/model-acot.md)、[训练](docs-site/docs/training.md)、[推理](docs-site/docs/inference.md)、[评测](docs-site/docs/evaluation.md) |
| 交互式文档工程 | VitePress + Vue；[图片查看组件](docs-site/docs/.vitepress/theme/components/ImageViewer.vue)，支持缩放和复制等交互（[提交记录](https://github.com/v34288154-eng/ACoT-VLA/commit/f375b147810d7b04278e85fea36f583f53257e54)） |
| 架构可视化 | Mermaid 图表随容器宽度缩放（[提交记录](https://github.com/v34288154-eng/ACoT-VLA/commit/8e40a193ec92a5c6a06b54e0a9021a7d9479f8ec)） |
| 文档自动化与质量检查 | [GitHub Actions 工作流](.github/workflows/docs.yml)配置站点构建、Mermaid 语法检查、内部链接和源码行号锚点检查；[Node 24 调整记录](https://github.com/v34288154-eng/ACoT-VLA/commit/e0385da0f3f34476e2e83e49954a5b48fd2a97ee) |

这些链接展示仓库中可检查的实现和提交历史，不代表本仓库独立训练了模型、复现了原论文结果或完成了真机实验。

## 建议阅读顺序 | Reading path

1. [架构总览](docs-site/docs/architecture.md)：从观测输入到动作输出，建立模块间联系。
2. [模型深潜](docs-site/docs/model-acot.md)：理解显式和隐式动作推理（EAR / IAR）。
3. [训练系统](docs-site/docs/training.md)与[推理服务](docs-site/docs/inference.md)：连接训练配置、模型与部署代码。
4. [快速上手](docs-site/docs/quickstart.md)：阅读原始实现的使用流程。

## 本地预览中文文档 | Preview locally

文档构建使用 Node.js 24（与仓库 CI 一致）。

```bash
git clone https://github.com/v34288154-eng/ACoT-VLA.git
cd ACoT-VLA/docs-site
npm ci
npm run dev
```

浏览器访问终端显示的本地地址。生产构建使用 `npm run build`；文档质量检查见 [CI 工作流](.github/workflows/docs.yml)。

---

## 上游研究简介 | Upstream research

以下模型介绍、基准结果、安装与训练说明沿用上游项目内容，供源码导读参考。数据和结论由原论文及上游项目报告，不作为本仓库的新实验结果。

### Overview (upstream)

Existing VLA models often rely on indirect reasoning like sub-task prediction (language) or goal image synthesis (vision), which lack the granular information required for precise execution. The upstream authors posit that the most effective form of reasoning is one that **deliberates directly in the action space**.

#### Key components

* **Explicit Action Reasoner (EAR):** A light-weight Transformer that synthesizes coarse-grained motion trajectories to provide direct motion cues.

* **Implicit Action Reasoner (IAR):** Extracts latent action priors from the internal representations of the VLM backbone using cross-attention modeling.

* **Action Chain-of-Thought (ACoT):** Together, EAR and IAR co-form an Action Chain-of-Thought, a reasoning paradigm where the deliberative process is formulated as structured action intents, enabling grounded and long-horizon policy learning.

![framework](docs/framework.png)

---

### Upstream news (historical)

- 🚀🚀 **The [test server](https://agibot-world.com/challenge2026/reasoning2action/quick-start) of AgiBot World Challenge @ ICRA 2026  is available now.**

- 🔥🔥 The minimal version of training code for [AgiBot World Challenge @ ICRA 2026](https://agibot-world.com/challenge2026) - Reasoning to Action track have been released.

- 🚀🚀 The training datasets of [AgiBot World Challenge @ ICRA 2026 - Reasoning to Action track](https://huggingface.co/datasets/agibot-world/AgiBotWorldChallenge-2026/tree/main/Reasoning2Action-Sim) have been released.

---

### ICRA 2026 baseline (upstream)

The upstream AgibotTech repository serves as the **official baseline implementation** for the **AgiBot World Challenge @ ICRA 2026**.

The competition configuration can be found at:

* **Config Path**: `src/openpi/training/config.py`
* **Config Name**: `acot_icra_simulation_challenge_reasoning_to_action`

---

### Performance benchmarks (reported by upstream)

ACoT-VLA achieves state-of-the-art performance on multiple simulation benchmarks and exhibits superior robustness under distribution shifts.

#### 1. LIBERO Benchmark

ACoT-VLA demonstrates significant improvements, particularly in the **LIBERO-Long** suite, by reducing ambiguity in mapping observations to actions.

| Method | Spatial | Object | Goal | Long | **Avg.** |
| --- | --- | --- | --- | --- | --- |
| $\pi_0$ | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 |
| $\pi_{0.5}$ | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |
| **ACoT-VLA (Frozen)** | **99.4** | **99.6** | 98.8 | 96.0 | **98.5** |
| **ACoT-VLA** | 98.6 | 99.0 | **99.4** | **97.0** | **98.5** |

> *Note: Models are trained on the LIBERO dataset. "Frozen" indicates the LLM backbone is frozen during training. All metrics are average success rates (%). The best results are highlighted in **bold**.*

#### 2. LIBERO-Plus Robustness Evaluation

ACoT-VLA shows pronounced robustness under challenging perturbations like camera-viewpoint shifts and sensor noise.

| Setting | Method | Camera | Robot | Language | Light | Background | Noise | Layout | **Avg.** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Zero-Shot** | $\pi_0^*$ | 61.0 | 40.8 | 63.5 | 89.3 | 84.1 | 80.1 | 76.4 | 69.4 |
| | $\pi_{0.5}^*$ | **75.8** | 79.4 | 83.3 | 95.5 | 95.0 | **89.6** | 87.0 | 85.7 |
| | **ACoT-VLA (Frozen)** | 68.9 | 80.3 | 84.1 | 95.6 | 93.1 | 81.5 | **88.3** | 83.6 |
| | **ACoT-VLA** | 72.6 | **82.6** | **87.5** | **97.7** | **96.5** | 87.8 | 88.1 | **86.6** |
| **SFT** | $\pi_0$ (Frozen) | 79.6 | 21.1 | 72.5 | 84.7 | 86.2 | 68.3 | 69.4 | 67.4 |
| | $\pi_{0.5}$ (Frozen) | 70.3 | 41.7 | **81.1** | **97.3** | 94.6 | 71.8 | 84.9 | 75.7 |
| | **ACoT-VLA (Frozen)** | 91.2 | 62.5 | 80.3 | 95.1 | 91.5 | 88.3 | 84.9 | 84.1 |
| | **ACoT-VLA** | **96.6** | **70.4** | 79.7 | 95.1 | **97.1** | **95.9** | **85.0** | **88.0** |

> *Note: Methods under **Zero-Shot** are trained on LIBERO and directly evaluated on LIBERO-Plus. **SFT** (Supervised Fine-Tuning) denotes models trained on the LIBERO-Plus training set. An asterisk (\*) denotes results reproduced using officially released checkpoints. "Frozen" indicates the LLM backbone is frozen during training. The best results are highlighted in **bold**.*

#### 3. VLABench

The upstream ACoT-VLA method delivers substantial gains in unseen-texture tracks and complex tabletop scenarios. Comparison based on **Intention Score (IS)** and **Progress Score (PS)**.

| Method | In-dist. (IS/PS) | Category (IS/PS) | Commonsense (IS/PS) | Instruction (IS/PS) | Texture (IS/PS) | **Avg. (IS/PS)** |
| --- | --- | --- | --- | --- | --- | --- |
| $\pi_0$ (Frozen) | 67.8 / 62.7 | 44.0 / 33.6 | 54.9 / **43.0** | **58.0** / 38.7 | 50.6 / 42.5 | 55.0 / 44.1 |
| $\pi_{0.5}$ (Frozen) | 75.0 / 60.8 | 49.6 / 35.3 | **57.5** / 41.6 | 57.1 / 30.3 | 62.0 / 47.4 | 60.2 / 43.1 |
| **ACoT-VLA (Frozen)** | **79.8 / 66.1** | **54.1 / 38.9** | 52.3 / 37.8 | 56.8 / **39.6** | **74.6 / 54.6** | **63.5 / 47.4** |

> *Note: "Frozen" indicates that the LLM backbone is frozen during training. The best results are highlighted in **bold**.*

---

### Original model: get started (upstream)

#### 1. Installation

The upstream project utilizes **uv** to manage the Python environment.

```bash
git clone https://github.com/AgibotTech/ACoT-VLA.git
cd ACoT-VLA
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

```

#### 2. Dataset Preparation

Datasets are processed into the **LeRobot format**.

```bash
python examples/libero/convert_libero_data_to_lerobot.py

```

#### 3. Training & Inference

Follow the standardized pipeline to compute normalization statistics and launch training.

```bash
# Compute stats
uv run scripts/compute_norm_stats.py --config-name <CONFIG_NAME>

# Start training
bash scripts/train.sh <CONFIG_NAME> <EXP_NAME>

# Launch policy server
bash scripts/server.sh <GPU_ID> <PORT>

```

---

### Upstream TODO list (historical)

* [x] Release core EAR and IAR training modules.
* [x] Release inference code.
* [x] Training configurations for **LIBERO**, **LIBERO-Plus**, and **VLABench**.
* [x] Official baseline for **AGIBot ICRA Simulation Challenge**.
* [ ] Add training configurations for **CALVIN**.
* [ ] Add training configurations for **RoboCasa**.
* [ ] Release model checkpoints.

---

## Citation (original paper)

```bibtex
@article{zhong2026acot,
  title={ACoT-VLA: Action Chain-of-Thought for Vision-Language-Action Models},
  author={Zhong, Linqing and Liu, Yi and Wei, Yifei and Xiong, Ziyu and Yao, Maoqing and Liu, Si and Ren, Guanghui},
  journal={arXiv preprint arXiv:2601.11404},
  year={2026}
}

```

## Acknowledgements & licensing

ACoT-VLA is built upon the [OpenPI](https://github.com/Physical-Intelligence/openpi) framework. Credit for the model and paper belongs to the original authors. This repository adds the Chinese documentation layer.

See the repository [LICENSE](LICENSE) file and the [upstream repository](https://github.com/AgibotTech/ACoT-VLA) for applicable notices. The checked-in LICENSE text is Apache 2.0; confirm the applicable license for individual upstream components and documentation before redistributing them.
