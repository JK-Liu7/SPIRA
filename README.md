<div align="center">
  
  # SPIRA
  
  ## Source or Prefix? Retaining What Helps the Target in Autoregressive 3D Medical Image Translation

  <p>
    <a href="https://arxiv.org/abs/2611.40158">
      <img src="https://img.shields.io/badge/ARXIV-2611.40158-238b7a?style=for-the-badge&labelColor=555555" alt="arXiv: 2611.40158">
    </a>
    <a href="https://spira-project.github.io/"><img src="https://img.shields.io/badge/PROJECT%20PAGE-WEBSITE-4f70c9?style=for-the-badge&labelColor=555555" alt="Project page"></a>
    <a href="https://github.com/JK-Liu7/SPIRA/blob/main/LICENSE">
      <img src="https://img.shields.io/badge/LICENSE-Apache%202.0-8059bd?style=for-the-badge&labelColor=555555" alt="License: Apache 2.0">
    </a>
  </p>
  
  [Junkai Liu](https://scholar.google.com/citations?user=w6XeRtAAAAAJ)<sup>1</sup>,
  [Anghong Du](https://scholar.google.com/citations?user=TMRAu_kAAAAJ)<sup>1</sup>,
  [Xiyuan Wang](https://openreview.net/profile?id=~Xiyuan_Wang4)<sup>2</sup>,
  [Le Zhang](https://scholar.google.com/citations?hl=en&user=gpbEdHEAAAAJ)<sup>1</sup>
  
  <sup>1</sup>School of Engineering, University of Birmingham<br>
  <sup>2</sup>School of Biological Science and Medical Engineering, Southeast University
  
  **SPIRA** (**Source-Prefix Influence-aware Residual Autoregression**) learns **how much target-prefix correction to retain** for source-conditioned **3D medical image translation**, balancing a fixed anatomical source with evolving target-side context.

</div>


## 📑 Table of Contents

- [🔎 Overview](#overview)
- [💡 Highlights](#highlights)
- [📊 Experimental Scope](#experimental-scope)
- [🗂️ Data Preparation](#data-preparation)
- [🛠️ Usage](#usage)
- [📜 License](#license)
- [🙏 Acknowledgements](#acknowledgements)
- [📮 Contact](#contact)
- [🔗 Citation](#citation)

<a id="overview"></a>

## 🔎 Overview

Translating between 3D medical imaging modalities requires preserving patient anatomy while recovering target-specific properties. The source volume provides a fixed, spatially aligned anatomical anchor; previously generated target blocks supply an evolving prefix. Their relative usefulness varies across regions.

**A strong correction is not always a useful correction.** How much the prefix changes a prediction (**effect**) does not tell us whether that change helps the true target (**utility**). Even a useful correction may not need to be retained in full.

<p align="center">
  <img src="assets/teaser.png" alt="SPIRA teaser: balancing source anatomy and target-prefix context" width="800">
</p>

SPIRA compares source-only and full-prefix logits from a shared predictor to isolate the **prefix correction**. During training, a target-aware oracle identifies the largest removable portion without increasing local target loss relative to the full-prefix prediction. A lightweight gate learns to match the oracle's predictive distribution and scales the correction token by token during generation, using only the source and generated prefix.

<p align="center">
  <img src="assets/framework.png" alt="SPIRA framework: shared predictor, maximal zero-regret oracle, and correction-aware gate" width="800">
</p>

See the [project page](https://spira-project.github.io/) for an interactive method walkthrough, qualitative comparisons, and detailed results.

<a id="highlights"></a>

## 💡 Highlights

<table>
  <thead>
    <tr>
      <th align="left" width="34%">Highlight</th>
      <th align="left">Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>🧩 <b>Source–Prefix Decomposition</b></td>
      <td>Uses one shared predictor with and without the visible target prefix. The logit difference isolates the prefix correction beyond the source-only prediction.</td>
    </tr>
    <tr>
      <td>↩️ <b>Maximal Zero-Regret Retraction</b></td>
      <td>A target-aware training oracle finds the largest removable portion of each correction without increasing local target loss relative to the full-prefix prediction at the current state.</td>
    </tr>
    <tr>
      <td>🎯 <b>Correction-Aware Gate</b></td>
      <td>A lightweight token-wise gate matches the oracle predictive distribution, adapting the source–prefix balance to each region using correction-aware features.</td>
    </tr>
    <tr>
      <td>🎯 <b>GT-Free Inference</b></td>
      <td>The target-aware oracle is used only during training; inference relies only on source and generated-prefix features.</td>
    </tr>
    <tr>
      <td>🧊 <b>3D Latent Autoregression</b></td>
      <td>Generates volumetric latent blocks sequentially with a source-conditioned Transformer in a frozen, non-causal VidTok-FSQ latent space.</td>
    </tr>
    <tr>
      <td>🪟 <b>Whole-Volume Generation</b></td>
      <td>Supports full-volume or sliding-window autoregressive inference with KV caching.</td>
    </tr>
  </tbody>
</table>

<a id="experimental-scope"></a>

## 📊 Experimental Scope

SPIRA is evaluated on **8 translation tasks across 3 datasets**.

| Dataset | Translation tasks | Access |
| --- | --- | --- |
| **BraTS 2024** | T1n → T1c; T1c → T1n; T2w → T2f; T2f → T1c | [Synapse](https://www.synapse.org/Synapse:syn53708249/wiki/626323) |
| **SynthRAD 2025** | MRI → CT; CBCT → CT | [Challenge website](https://synthrad2025.grand-challenge.org/synthrad2025/) |
| **AutoPET** | CT → PET; PET → CT | [AutoPET III](https://autopet-iii.grand-challenge.org/) |

The experiments evaluate translation quality using metrics including **PSNR, SSIM, LPIPS, and FID**, together with ROI reconstruction, statistical analysis, and downstream segmentation evaluation.

Mechanistic analyses examine the utility–effect gap, agreement with the training oracle, and how selective retraction improves free-running generation.

<a id="data-preparation"></a>

## 🗂️ Data Preparation

Download the datasets through the links [above](#experimental-scope) and prepare separate training and validation JSON datalists. Each entry describes one modality of one case, for example:

```json
[
  {
    "case_id": "case_001",
    "cohort": "cohort_a",
    "modality": "t1n",
    "image": "case_001/t1n.nii.gz"
  },
  {
    "case_id": "case_001",
    "cohort": "cohort_a",
    "modality": "t1c",
    "image": "case_001/t1c.nii.gz"
  }
]
```

All modalities from the same case should be spatially registered to the same grid. Update the corresponding YAML files in `configs/` with the dataset paths, modality pair, and tokenizer checkpoint.

<a id="usage"></a>

## 🛠️ Usage

### Installation

Use Python 3.11 and install a compatible PyTorch build, then run:

```bash
python -m pip install -r requirements.txt
```

Latent generation and image decoding additionally require the public [VidTok](https://github.com/microsoft/VidTok) implementation. Place the VidTok source and checkpoint according to the paths specified in the latent configuration.

### 1. Generate latent caches

For BraTS 2024:

```bash
python spira_ar/tools/precompute_vidtok_latents_overlap.py \
  --dataset brats24 \
  --config configs/latent_brats24.yaml \
  --split train
```

```bash
python spira_ar/tools/precompute_vidtok_latents_overlap.py \
  --dataset brats24 \
  --config configs/latent_brats24.yaml \
  --split val
```

For SynthRAD or AutoPET, replace the dataset name and latent configuration accordingly.

### 2. Train SPIRA

```bash
python spira_ar/train_spira.py --config configs/brats24.yaml
```

### 3. Full-volume inference

```bash
python spira_ar/infer_spira.py \
  --config configs/brats24.yaml \
  --ckpt outputs/brats24/t1n_to_t1c/last.pt \
  --use-ema \
  --output-dir outputs/brats24/predictions
```

<a id="license"></a>

## 📜 License

SPIRA's source code is released under the [Apache License 2.0](https://github.com/JK-Liu7/SPIRA/blob/main/LICENSE). Third-party components retain their respective licenses.

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

Our implementation builds on [MONAI](https://github.com/Project-MONAI/MONAI), [VidTok](https://github.com/microsoft/VidTok), and [LlamaGen](https://github.com/FoundationVision/LlamaGen). We thank their authors and contributors for sharing the code and tools that supported this work.

<a id="contact"></a>

## 📮 Contact

For help with SPIRA, suggestions, or potential research collaborations, please contact Junkai Liu at [jxl1920@student.bham.ac.uk](mailto:jxl1920@student.bham.ac.uk) or [liujk1997@gmail.com](mailto:liujk1997@gmail.com). You can also [open an issue](https://github.com/JK-Liu7/SPIRA/issues) for implementation questions and bug reports.

<a id="citation"></a>

## 🔗 Citation

```bibtex
@article{liu2026source,
  title={Source or Prefix? Retaining What Helps the Target in Autoregressive 3D Medical Image Translation},
  author={Liu, Junkai and Du, Anghong and Wang, Xiyuan and Zhang, Le},
  journal={arXiv preprint arXiv:2611.40158},
  year={2026}
}
```
