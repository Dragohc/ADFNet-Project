# ADFNet

**An Asymmetric Decoupled Fusion Network for Lightweight RGB-T UAV Wildfire Segmentation**

This repository provides a PyTorch implementation of [ADFNet](adfnet/model.py) for wildfire segmentation from aligned RGB and infrared images. [HPSG](adfnet/gates.py) uses infrared features to filter RGB responses at the end of encoder stage 3. Three SAFM decoder levels recover spatial detail, and [ADR](adfnet/loss.py) provides additional supervision during training.

## Installation

The paper reports PyTorch 1.13. This implementation was tested on CPU with Python 3.10 using both PyTorch 1.13.1 and 2.6.0. Install a [PyTorch build](https://pytorch.org/get-started/locally/) for your hardware, then run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py smoke --device cpu
```

The smoke test checks a forward pass with synthetic inputs and requires no datasets or pretrained weights.

## Data preparation

Request images and annotations from the dataset providers below.

| Dataset | Access | Root |
| --- | --- | --- |
| Day-and-Night (RGB–LWIR) | [Rui et al.](https://doi.org/10.1016/j.jag.2023.103554) | `data/day/` |
| CFDB (RGB–NIR) | [University of Corsica](https://cfdb.univ-corse.fr/demarches_page_137_menu%2C3.htm) | `data/cf/` |

Store aligned PNGs in `rgb/`, `thermal/` and `labels/`. Use matching filenames across folders or the CFDB convention `001_rgb.png`, `001_nir.png` and `001_gt.png`. Encode background as 0 and fire as 1 or 255.

Use one RGB filename per line in each split file. See the [data loader](adfnet/data.py) for filenames and expected sample counts.

## Training

Place the [ImageNet-pretrained MiT-B0 backbone](https://github.com/NVlabs/SegFormer#training) at `weights/mit_b0.pth`. Train on Day-and-Night first, then fine-tune on CFDB using the resulting checkpoint. The commands use the [default schedules](adfnet/config.json).

```bash
python run.py train --data daynight --root data/day --out runs/day
python run.py train --data cfdb --root data/cf --init runs/day/epoch-200.pt --out runs/cf
```

## Evaluation

```bash
python run.py eval --data daynight --root data/day --checkpoint runs/day/epoch-200.pt --out runs/day_eval
python run.py eval --data cfdb --root data/cf --checkpoint runs/cf/epoch-30.pt --out runs/cf_eval
```

Each evaluation computes precision, recall, F1 and fire IoU from the full test-set confusion matrix and saves them in `metrics_summary.csv`. Add `--save-masks` to export predictions and error maps.

For threshold sweeps and inference timing, see `python run.py sweep --help` and `python run.py bench --help`.
