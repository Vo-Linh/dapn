# Regularising the Segmentation Feature Manifold: Unsupervised Anchor Learning for Very-High-Resolution Remote Sensing


A plug-and-play decode-head mixin that couples over-parameterised, class-agnostic dynamic-anchor prototypes with boundary-aware supervision for satellite image segmentation. Both mechanisms act only at training time, so DAPN adds **no inference cost**.

> **Results:** DAPN achieves **72.07% mIoU** on OpenEarthMap with a UNetFormer host, surpassing the strongest baseline (PyramidMamba) by **+1.27 mIoU**.

## Highlights

- **Dynamic Anchor Module** — Learnable prototypes with differentiable EM refinement and quality gating
- **Prototype Memory Bank** — Cross-batch class-conditioned prototypes with EMA updates
- **Boundary-Aware Loss** — Sobel/Laplacian boundary detection that sharpens edges between visually similar land-cover classes
- **Plug-and-Play** — `DAPCNHeadMixin` wires DA losses into any decode head via Python mixin
- **Zero Inference Overhead** — All auxiliary losses are training-only; identical inference speed to baseline

## Results

### OpenEarthMap Benchmark (Full Training Set)

|            Method            |      mIoU      |   Background   |    Bareland    |    Rangeland    |    Developed    |      Road      | Tree |      Water      |   Agriculture   |    Building    |
| :---------------------------: | :-------------: | :-------------: | :-------------: | :-------------: | :-------------: | :-------------: | :---: | :-------------: | :-------------: | :-------------: |
|          UNetFormer          |      68.0      |      97.2      |      42.8      |      56.2      |      53.5      |      60.9      | 70.2 |      77.4      |      76.6      |      76.9      |
|         PyramidMamba         |      70.8      |      97.4      |      45.0      |      59.4      |      57.9      |      64.9      | 72.1 |      81.3      |      79.4      |      79.6      |
|  **DAPN (UNetFormer)**  | **72.07** | **96.36** | **49.70** |      59.65      | **59.77** | **67.29** | 73.14 | **81.88** |      78.74      | **82.13** |
| **DAPN (PyramidMamba)** |      71.91      |      96.09      |      48.73      | **60.06** |      59.97      |      66.57      | 72.88 |      81.30      | **79.38** |      82.17      |

### Ablation: Training-Set Size

|    Architecture    |   500 imgs   |   1000 imgs   |   1500 imgs   |
| :-----------------: | :-----------: | :-----------: | :-----------: |
|  UNetFormer + DAPN  | 67.25 (+7.14) | 68.40 (+3.33) | 70.59 (+3.95) |
|  SegFormer + DAPN  | 58.33 (+5.14) | 62.10 (+7.48) | 64.74 (+8.96) |
| PyramidMamba + DAPN | 67.42 (+1.01) | 69.67 (+1.82) | 70.43 (+1.73) |

## Getting Started

### Prerequisites

- Python 3.10+
- PyTorch >= 1.8
- [mmcv-full](https://github.com/open-mmlab/mmcv) >= 1.3.7, <= 1.7.2
- [timm](https://github.com/rwightman/pytorch-image-models)

### Installation

```bash
# Clone the repository
git clone https://github.com/HuanLuongMinh/DAPN-for-VHR-Remote-Sensing-Segmentation
cd DAPN-for-VHR-Remote-Sensing-Segmentation

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .
```

### Dataset

Prepare [OpenEarthMap](https://open-earth-map.org/) data following the official instructions. Organise splits as:

```
data/openearthmap/
├── images/
│   ├── train_500/
│   ├── train_1000/
│   ├── train_1500/
│   └── val_2000/
└── annotations/
    ├── train_500/
    ├── train_1000/
    ├── train_1500/
    └── val_2000/
```

### Training

```bash
# Single GPU
python tools/train.py configs/unetformer/unetformer_openearthmap_train1500_40k.py

# Multi-GPU (e.g., 4 GPUs)
bash tools/dist_train.sh configs/unetformer/unetformer_openearthmap_train1500_40k.py 4
```

### Evaluation

```bash
python tools/test.py <config> <checkpoint> --eval mIoU
```

## Project Structure

```
dapn/
├── configs/                         # Experiment configs (paper-faithful)
│   ├── _base_/                      # Shared base configs
│   │   ├── default_runtime.py       # Logging, hooks, checkpoint config
│   │   ├── datasets/                # OEM val split (2000 images)
│   │   └── schedules/               # 40k iter AdamW schedule
│   ├── segformer/                   # SegFormer MiT-B5 × {500,1k,1.5k}
│   ├── unetformer/                  # UNetFormer × {500,1k,1.5k} + ablations
│   │   └── ablation_dapn/           # Tables 1–3: T, K', loss component ablations
│   └── pyramidmamba/               # PyramidMamba × {500,1k,1.5k} + baselines
│       └── baseline/               # Without DAPN (Table 5 reference)
├── mmseg/                           # Core framework (vendorized MMSeg v0.16.0)
│   ├── models/
│   │   ├── backbones/               # TIMMBackbone, UNetFormer, PyramidMamba encoders
│   │   ├── decode_heads/            # Segmentation heads + DAPN mixin
│   │   ├── losses/                  # DAPGLoss, AffinityBoundaryLoss
│   │   └── utils/                   # DynamicAnchorModule, PrototypeMemory, dapcn_utils
│   ├── datasets/                    # OpenEarthMap dataset + pipelines
│   └── core/                        # Evaluation hooks, samplers
├── tools/
│   ├── train.py                     # Single-GPU training
│   ├── test.py                      # Evaluation
│   ├── dist_train.sh                # Multi-GPU launcher
│   └── vis/                         # Visualization & diagnostic scripts
└── docs/                            # Experiment logs and internal docs
```

## Loss Formulation

DAPN augments the standard cross-entropy loss with two training-time auxiliary terms:

$$
\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_{\text{bnd}} \mathcal{L}_{\text{bnd}} + \lambda_{\text{dapg}} \mathcal{L}_{\text{DAPG}}
$$

|             Loss             | Default Weight | Description                                                 |
| :---------------------------: | :------------: | :---------------------------------------------------------- |
|  $\mathcal{L}_{\text{CE}}$  |      1.0      | Standard per-pixel cross-entropy                            |
| $\mathcal{L}_{\text{bnd}}$ |      0.30      | Binary boundary detection (Sobel-derived)                   |
| $\mathcal{L}_{\text{DAPG}}$ |      0.10      | Dynamic Anchor Prototype Grouping (intra + inter + quality) |

## Extending DAPN

To apply DAPN to a new decode head:

```python
from mmseg.models.decode_heads.dapcn_head_mixin import DAPCNHeadMixin

class MyDAPNHead(DAPCNHeadMixin, BaseDecodeHead):
    def __init__(self, da_position='before_fusion', dynamic_anchor=None, **kwargs):
        super().__init__(init_cfg=kwargs.get('init_cfg'))
        self.init_dapcn(da_position=da_position, dynamic_anchor=dynamic_anchor, ...)
```

## Citation

```bibtex
@article{luong2026dapn,
  title={Regularising the Segmentation Feature Manifold: Unsupervised Anchor Learning for Very-High-Resolution Remote Sensing},
  author={Luong, Minh-Huan and Vo, Van-Linh and Phan, Van-Ca and Truong, Ngoc-Son and Phan, Hoc and Nguyen, Manh-Hung},
  journal={Preprint submitted to Elsevier},
  year={2026}
}
```

## Acknowledgements

- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) — base segmentation framework (v0.16.0, vendorized)
- [OpenEarthMap](https://open-earth-map.org/) — remote sensing benchmark dataset

## License

This project is released under the [MIT License](LICENSE).
