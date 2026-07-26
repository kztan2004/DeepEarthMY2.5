# DeepEarthMY2.5

**Benchmarking Deep Learning Architectures for Tropical Land-Cover Classification and Semantic Segmentation**

Final Year Project — Faculty of Computing and Informatics, Multimedia University

Supervised by Dr. Chih-Yang Pee and A.P. Dr. Lai-Kuan Wong

📄 [Research Paper](./research_paper.pdf) · 🖼️ [Poster](./poster.pdf)

---

## Abstract

DeepEarthMY2.5 is a 5,000-image tropical satellite-imagery dataset addressing the geographic underrepresentation of rural East Malaysia in existing land-cover benchmarks. This work benchmarks eight deep learning architectures — spanning convolutional, transformer, and state-space model families — across two tasks: binary rural/urban classification and 7-class semantic segmentation. Cross-climate generalization is evaluated via zero-shot transfer to the LoveDA benchmark, without fine-tuning on the target domain, to assess whether tropical-trained representations transfer to unseen geography and climate.

## Poster

The full research poster is available at [poster.pdf](./poster.pdf).

## Dataset

| | DeepEarthMY2.0 (baseline) | DeepEarthMY2.5 |
|---|---|---|
| Focus | Peninsular Malaysia | Adds rural East Malaysia coverage |
| Images | 4634 | 5,000 |
| Tasks | Classification, Segmentation | Classification, Segmentation |

Baseline performance on DeepEarthMY2.0 was established in Mohammed Najib et al. (2025).

## Methodology

**Classification (binary rural/urban)**
EfficientNetV2-B2 · MaxViT · Swin-T · VMamba

**Segmentation (7-class semantic)**
DC-Swin · PIDNet-S · HRFormer · Mask2Former

**Cross-domain evaluation**
All eight models are evaluated zero-shot on LoveDA — a benchmark drawn from a different climate and geographic distribution — to measure generalization without any target-domain fine-tuning.

## Repository Structure

```
DeepEarthMY2.5/
├── Classification/               # Classification model training & evaluation
├── Segmentation/                 # Segmentation model training & evaluation
├── z_DeepEarthMY2.5_Exploration/ # Dataset exploration & analysis
├── command.txt                   # Reference training/run commands
├── research_paper.pdf            # Full research paper
└── poster.pdf                    # Conference/defense poster
```

## Key Results

| Finding | Detail |
|---|---|
| Best in-domain segmentation | PIDNet-S — highest mIoU on DeepEarthMY2.5 |
| Most cross-domain robust classifier | EfficientNetV2-B2 — ~26–28% F1 drop on LoveDA |
| Smallest segmentation domain gap | Mask2Former — ~27% drop |
| Largest cross-domain drop | Swin-T — highest in-domain F1 (0.9262), but ~72.9% drop on transfer |
| Domain-shift class stability | Buildings and roads remain discriminable across domains; agriculture, forest, and barren land degrade sharply |

Full quantitative results, ablations, and discussion are available in the [research paper](./research_paper.pdf).

## Tech Stack

- **PyTorch** — model implementation, training, and evaluation
- **CNN, Transformer, and State-Space architectures** — EfficientNet, Swin/MaxViT/HRFormer transformers, VMamba, Mask2Former, PIDNet
- **LoveDA** — zero-shot cross-domain evaluation benchmark

## Citation

If referencing this work, please cite the accompanying paper (see [research_paper.pdf](./research_paper.pdf)) and Mohammed Najib et al. (2025) for the DeepEarthMY2.0 baseline.

## Acknowledgements

Developed as a Final Year Project at the Faculty of Computing and Informatics, Multimedia University, under the supervision of Dr. Chih-Yang Pee and A.P. Dr. Lai-Kuan Wong.
