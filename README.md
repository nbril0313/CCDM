# CCDM

Official implementation of **Conditional-Composition Domain Match (CCDM)** from

> **Training-Free Metrics for Synthetic Object Detection Data: A Proxy for Detector Performance**
> Myeongseok Nam, Donghun Yeo, Seungwook Kim. WACV 2027.

[Project page](https://nbril0313.github.io/CCDM/) · [Paper](https://arxiv.org/abs/2606.19817)

> **Release status.** The metric implementation is being prepared for public release and
> will be added to this repository once the internal approval completes. Until then this
> repository holds the project page and the documentation of the upcoming package.

CCDM ranks candidate synthetic training sets for object detection by their expected
downstream utility, without training a detector. It turns any feature-space distance
(FID, KID, MMD, ...) into a composition-stratified comparison: candidate and target
images are split into strata by per-image metadata (object count and box scale,
optionally dominant class), appearance is compared within each stratum, and a
composition penalty is added.

```
CCDM(C, T) = D_cond + D_global * D_comp
```

- `D_cond`: base distance computed within each stratum, weighted by the target's stratum mass
- `D_global`: base distance on the full sets
- `D_comp`: Jensen-Shannon divergence between the stratum proportions of the two sets

Lower is closer to the target.

## Installation

```bash
git clone https://github.com/nbril0313/CCDM.git
cd CCDM
pip install -e .
```

Python 3.10 to 3.12. Dependency versions are pinned in `pyproject.toml` to the
environment used for the paper results.

## Quick start

### 1. Describe each image set with a manifest

A manifest lists every image with a few metadata fields derived from its boxes.

```python
from pathlib import Path
from ccdm import build_manifest_from_records, write_manifest

records = [
    {
        "image_path": "/path/to/images/0001.jpg",
        "sequence_id": "0001",          # image stem for non-video data
        "frame_id": 0,                  # 0 for non-video data
        "width": 640, "height": 480,
        "object_count": 3,
        "mean_bbox_area_ratio": 0.021,  # mean of box_area / image_area
        "max_bbox_area_ratio": 0.054,
        "present_class_ids": [0, 2],    # sorted, deduplicated
        "dominant_class_id": 0,         # most frequent class, or None
    },
    # one entry per image
]
manifest = build_manifest_from_records(
    name="target", dataset_root=Path("/path/to/images"), records=records,
)
write_manifest(manifest, Path("target_manifest.json"))
```

Build one manifest for the **target** (reference) set and one for each **candidate**
training set. If the target images have no annotations, the metadata can come from
an off-the-shelf detector's predictions (see the paper, Section 5.3).

### 2. Compute the metrics

From the command line:

```bash
python scripts/compute_metrics_cli.py \
    --target target_manifest.json \
    --candidate candidate_manifest.json \
    --report report.json
```

Or from Python:

```python
from ccdm import compute_metrics

metrics = compute_metrics("target_manifest.json", "candidate_manifest.json")
print(metrics["ccdm_classaware_mmd_rbf_multiscale_clip"])
```

`compute_metrics` returns a flat `dict[str, float]`. Run it once per candidate and
rank the candidates by the score.

A runnable example on public COCO val2017 images is in `examples/coco_example.py`.
It scores a candidate with the same composition as the target and a candidate made
only of single-object images. Both CCDM variants rank the matched candidate closer.
On a CPU it takes about 4 minutes with 500 images per set.

```bash
python examples/coco_example.py --coco-root /path/to/coco --n 500
```

**Set size.** Class-aware strata split each set further by dominant class, so they
need more images per set. With a few hundred images, many class-aware strata fall
below the minimum sample count and the class-aware variant becomes unreliable. Use
the shared variant for small sets, and the class-aware variant when each set has
thousands of images. The paper uses 5,000 reference images for COCO.

## Metrics

| Group | Keys |
|---|---|
| Base distances (CLIP, DINOv2, Inception features) | `fid`, `kid`, `fcd_clip_fd`, `dino_fd`, `mmd_rbf_{clip,dino}`, `mmd_rbf_multiscale_{clip,dino}`, `swd_{clip,dino}`, `sinkhorn_{clip,dino}`, `energy_{clip,dino}`, `cmd_{clip,dino}`, `wasserstein_{clip,dino}`, `gw_{clip,dino}` |
| CCDM, shared strata (object count × box scale) | `ccdm_shared_<base>` |
| CCDM, class-aware strata (object count × box scale × dominant class) | `ccdm_classaware_<base>` |
| Support and coverage (higher is better) | `support_overlap`, `support_precision_dino`, `support_recall_dino`, `prototype_coverage` |
| Candidate-only penalty | `redundancy_penalty` |
| Metadata only | `class_distribution_distance`, `sequence_normalized_entropy_gap`, `sequence_top1_share_gap`, `conditional_structure_distance` |

The variants reported as best in the paper:

| Dataset | Key |
|---|---|
| COCO | `ccdm_classaware_mmd_rbf_multiscale_clip` |
| VisDrone-DET | `ccdm_shared_mmd_rbf_dino` |

Strata: object count bins solo (1), few (2 to 5), crowded (6 or more), crossed with
box scale bins (< 0.001, < 0.005, < 0.02, ≥ 0.02 of the image area). Strata with fewer
than 4 samples are skipped (8 for FID and KID).

## Reproducibility

Seeds are fixed at import time. On CPU with the pinned dependencies, metric values
are bit-identical across machines. On GPU, some CUDA kernels are not deterministic,
so values can differ slightly across hardware and drivers. Use `device="cpu"` when
exact agreement is needed.

## Scope

This repository contains the metric implementation only. The synthetic training sets
and the generation pipeline used in the paper are not released.

Detector training in the paper uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
(AGPL-3.0), which is not part of this repository.

## Citation

```bibtex
@inproceedings{nam2027ccdm,
  title     = {Training-Free Metrics for Synthetic Object Detection Data: A Proxy for Detector Performance},
  author    = {Nam, Myeongseok and Yeo, Donghun and Kim, Seungwook},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).

The feature extractors load pretrained CLIP, DINOv2, and Inception weights, which are
distributed under their own licenses.
