<div align="center">

# Extremely Target-Consistent Multimodal Distributed Image Compression

**Official PyTorch Implementation of TC-MDIC**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Conference](https://img.shields.io/badge/CVPR%202026-MDIC-4B8BBE)](https://arxiv.org/abs/2605.22061)
[![Status](https://img.shields.io/badge/Paper-Under%20Review-00629B)](#citation)
[![Code](https://img.shields.io/badge/Code-Released-2EA44F)](https://github.com/Mommqq/TC-MDIC)

**Guojun Xu**, **Yaning Xie**, **Mingyang Zhang**, **Jianwen Xiang**, **Cheng Tan**, **Yanchao Yang**, **Junwei Zhou\***

*School of Artificial Intelligence, Wuhan University of Technology*

[Overview](#overview) · [Architecture](#architecture) · [Installation](#installation) · [Datasets](#dataset-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Key Results](#key-results) · [Citation](#citation)

</div>

---

## Overview

**TC-MDIC** is a multimodal distributed image compression framework with target-consistent side-information gating for extremely low bitrates:

- **Independent Target Coding**: A frozen VAE encoder, `HyperEncoder` ($H_{ax}, Q_x$), and an autoregressive Transformer entropy model (`LatentTransformer`, $p_\psi$) independently encode $I_x$.
- **Text-Supervised Object Prior (VMGM-TS)**: `CommonPrior` ($f_m$) predicts an object-related spatial prior supervised by masked object-noun prediction (`MaskedObjectPredictor`, $\mathcal{L}_{\rm mask}$).
- **Target-Consistent Side-Information Gating (TC-SIG)**: `SupervisedConsistencyEstimator` performs bidirectional feature matching with learnable rejection logits to compute matching mass $q$, reciprocal consistency $c$, and aligned feature error $e$. `ConsistencyThreeStateHead` ($f_s$) predicts **support**, **unknown**, and **conflict** probabilities $(p_s, p_u, p_c)$ and produces the reliability map $r$.
- **Reliability-Controlled Multimodal Reconstruction**: The reliability map $r$ and projected side map $r^y$ regulate category supplementation ($G_1$, `CSIfusion`), detail supplementation ($G_2$, `MaskGuidedFusionBlock`), and BLIP-2 caption conditioning ($\rho = \mathrm{mean}(r)$) for 10-step velocity-prediction diffusion decoding.
- **Differentiable Rate Optimization**: An RDVQ-based soft-assignment rate objective ($\bar{R}_{\rm soft}$) with straight-through autoregressive context jointly optimizes target coding and reconstruction.

<div align="center">
  <img src="assets/motivation.png" width="56%" alt="TC-MDIC Motivation" />
</div>

---

## Architecture

<div align="center">
  <img src="assets/framework.png" width="96%" alt="TC-MDIC Framework" />
</div>

---

## Installation

```bash
conda create -n tcmdic python=3.10 -y
conda activate tcmdic
pip install -r requirements.txt
```

Pretrained backbones:
- `stabilityai/stable-diffusion-2-1` (`--pretrained_model_name_or_path`)
- `Salesforce/blip2-opt-2.7b-coco` (`--blip_model`)

---

## Dataset Preparation

### KITTI Stereo

```text
<kitti_root>/
├── data_paths/
│   ├── KITTI_stereo_train.txt
│   ├── KITTI_stereo_val.txt
│   └── KITTI_stereo_test.txt
└── ...
```

Images are center-cropped to $370\times740$, resized to $128\times256$, and normalized to $[-1, 1]$.

### Cityscapes

```text
<cityscapes_root>/
├── leftImg8bit/{train,val,test}/<city>/*_leftImg8bit.png
└── rightImg8bit/{train,val,test}/<city>/*_rightImg8bit.png
```

Images are resized to $128\times256$ and normalized to $[-1, 1]$.

---

## Training

### KITTI Stereo

```bash
python train.py \
  --pretrained_model_name_or_path /path/to/stable-diffusion-2-1 \
  --dataset KITTI_Stereo \
  --dataset_path /path/to/kitti \
  --target_rate 0.0937 \
  --rate_loss_weight 10.0 \
  --train_batch_size 8 \
  --mixed_precision bf16 \
  --use_adafactor \
  --gradient_checkpointing \
  --output_dir outputs/kitti_0.0937
```

### Cityscapes

```bash
python train.py \
  --pretrained_model_name_or_path /path/to/stable-diffusion-2-1 \
  --dataset Cityscape \
  --dataset_path /path/to/cityscapes \
  --target_rate 0.0937 \
  --rate_loss_weight 10.0 \
  --train_batch_size 8 \
  --mixed_precision bf16 \
  --use_adafactor \
  --gradient_checkpointing \
  --output_dir outputs/cityscapes_0.0937
```

<details>
<summary><b>Default Hyperparameters</b></summary>

| Parameter | Default | Symbol |
| :--- | :---: | :---: |
| Resolution | $128\times256$ (`--resolution 128`) | $H \times W$ |
| Batch size | `8` | -- |
| Backbone / Controller LR | `1e-6` / `1e-5` | -- |
| Loss weights ($\mathcal{L}_{\rm mask}, \mathcal{L}_{\rm state}, \mathcal{L}_{\rm match}$) | `0.1`, `1.0`, `1.0` | $\lambda_m, \lambda_s, \lambda_a$ |
| State class weights | `(4, 1, 1)` (`--support_class_weight 4.0`) | $(w_s, w_u, w_c)$ |
| Reliability threshold / Unknown usage / Side key threshold | `0.75`, `0.25`, `0.5` | $\theta_r, \kappa_r, \tau_y$ |
| RDVQ temperature | `0.1` | $\tau_R$ |
| Gumbel mask temperature | init `5.0`, decay `0.99`/epoch, min `0.5`, threshold `0.9` | $\tau_m$ |
| Diffusion sampling steps | `10` | -- |

</details>

---

## Evaluation

```bash
python eval.py \
  --pretrained_model_name_or_path /path/to/stable-diffusion-2-1 \
  --checkpoint outputs/kitti_0.0937/best_checkpoint.pt \
  --dataset KITTI_Stereo \
  --dataset_path /path/to/kitti \
  --split test \
  --target_rate 0.0937 \
  --corruption_mode identity \
  --num_inference_steps 10 \
  --reliability_threshold 0.75 \
  --output_dir eval_outputs/kitti_identity
```

Set `--corruption_mode` to `identity`, `shuffle`, or `global_drop` for matched, mismatched, and missing SI evaluation.

---

## Key Results

- **SI Reliability**: Mean **support** probabilities of **96.88%** (KITTI Stereo) / **96.02%** (Cityscapes) under matched SI, **conflict** probabilities of **92.32%** / **94.07%** under mismatched SI, and **unknown** probabilities of **99.92%** / **99.98%** under missing SI.
- **Robustness vs. MDIC (KITTI Stereo)**: **+8.03 dB** PSNR / **-0.184** LPIPS under mismatched SI, and **+7.19 dB** PSNR / **-0.341** LPIPS under missing SI.
- **Efficiency (RTX 4090, $128\times256$, 10 steps)**: **0.021 s** encoding and **0.331 s** decoding (**0.352 s** total).

---

## Citation

```bibtex
@article{xu2026tcmdic,
  title={Extremely Target-Consistent Multimodal Distributed Image Compression},
  author={Xu, Guojun and Xie, Yaning and Zhang, Mingyang and Xiang, Jianwen and Tan, Cheng and Yang, Yanchao and Zhou, Junwei},
  journal={Under Review},
  year={2026}
}

@inproceedings{xu2026mdic,
  title={Distributed Image Compression with Multimodal Side Information at Extremely Low Bitrates},
  author={Xu, Guojun and Xie, Yaning and Zhang, Mingyang and Xiang, Jianwen and Tan, Cheng and Yang, Yanchao and Zhou, Junwei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

---

## Acknowledgments

Built upon [PerCo](https://github.com/Nikolai10/PerCo), [MDIC](https://arxiv.org/abs/2605.22061), [RDVQ](https://github.com/CVL-UESTC/RDVQ), [Diffusers](https://github.com/huggingface/diffusers), and [CompressAI](https://github.com/InterDigitalInc/CompressAI).
