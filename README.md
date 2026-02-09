# Object Detection Label Quality

> Detect annotation errors in object detection datasets by scoring bounding boxes for overlooked objects, class swaps, and bad localization.

## Overview

### What is this?

This workflow audits the annotation quality of object detection datasets. Given a set of images with bounding box annotations and predictions from a trained detector, it identifies which images likely contain labeling errors — missing objects, wrong class labels, or poorly drawn boxes.

### Why use this?

Annotation errors in object detection datasets silently degrade model performance. Manual review of thousands of images is impractical. This workflow automates the detection of three common error types:

- **Overlooked objects**: An object is present but has no annotation.
- **Class swaps**: A bounding box exists in the right location but has the wrong class label.
- **Bad localization**: A box has the correct class but poorly drawn boundaries.

Without this workflow, these errors go undetected and cause models to learn incorrect patterns.

### When to use this?

Use this workflow when you have:
- An object detection dataset with bounding box annotations (any format convertible to `[x1, y1, x2, y2]`).
- Predictions from a trained model on that dataset (ideally out-of-sample, e.g., via cross-validation).

**Example use cases:**
- Auditing a newly annotated dataset before training.
- Diagnosing why model performance plateaus despite more data.
- Prioritizing images for re-annotation in an active learning loop.

---

## Quick Start

### Prerequisites

- Python 3.10+
- numpy >= 1.22.0
- matplotlib >= 3.5.0 (for visualization only)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cleanlab-cleanlab-object-detection-label-quality.git
cd workflow-cleanlab-cleanlab-object-detection-label-quality
pip install -r requirements.txt
```

### Basic Usage

Run the synthetic demo (no data or model needed):

```bash
python examples/synthetic_demo.py
```

Run on your own data:

```bash
python scripts/run_quality_analysis.py \
    --labels data/labels.npy \
    --predictions data/predictions.npy \
    --top-k 20
```

---

## Project Structure

```
workflow-cleanlab-cleanlab-object-detection-label-quality/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default scoring/filtering parameters
├── src/
│   ├── __init__.py
│   ├── scoring/
│   │   ├── __init__.py
│   │   └── rank.py               # Per-image and per-box quality scoring (ObjectLab)
│   ├── filtering/
│   │   ├── __init__.py
│   │   └── filter.py             # Issue identification via AP-based thresholding
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── summary.py            # Image visualization and dataset statistics
│   └── utils/
│       ├── __init__.py
│       ├── constants.py           # Algorithm constants and hyperparameters
│       └── helpers.py             # Numeric utilities and input validation
├── scripts/
│   ├── run_quality_analysis.py    # Main analysis entry point
│   └── visualize_issues.py        # Visualize detected issues on images
├── examples/
│   └── synthetic_demo.py          # Self-contained demo with generated data
└── .gitignore
```

**Why this structure?** This is a data quality evaluation workflow, so the code is organized by analysis stage: **scoring** (compute quality metrics), **filtering** (flag issues), and **visualization** (inspect results). Shared constants and utilities are isolated in `utils/`. This separation makes it straightforward to use individual components independently or to extend the pipeline with custom scoring methods.

---

## Configuration

The default parameters are in `config/default.yaml`. Key parameters:

### Scoring Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `alpha` | Weight between IoU and Euclidean distance in similarity computation | `0.9` |
| `low_probability_threshold` | Min confidence for bad-localization scoring | `0.5` |
| `high_probability_threshold` | Min confidence for overlooked/swap scoring | `0.95` |
| `temperature` | Softmin temperature (lower = closer to min pooling) | `0.1` |

### Aggregation Weights

| Weight | Description | Default |
|--------|-------------|---------|
| `overlooked` | Weight for overlooked object scores | `0.333` |
| `swap` | Weight for class swap scores | `0.333` |
| `badloc` | Weight for bad localization scores | `0.334` |

Weights must be non-negative and sum to 1.0. Increase a weight to prioritize that error type.

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Labels and Predictions

Format your data into the expected structure:

```python
import numpy as np

# Labels: list of dicts, one per image
labels = [
    {
        "bboxes": np.array([[x1, y1, x2, y2], ...]),  # shape (L, 4)
        "labels": np.array([class_idx, ...]),           # shape (L,)
    },
    ...
]

# Predictions: list of per-class arrays, one per image
# predictions[i][k] is an (M, 5) array of [x1, y1, x2, y2, confidence]
predictions = [
    [
        np.array([[x1, y1, x2, y2, prob], ...]),  # class 0
        np.array([[x1, y1, x2, y2, prob], ...]),  # class 1
        ...
    ],
    ...
]
```

Coordinates should be in `[x1, y1, x2, y2]` (top-left, bottom-right) pixel format. Use out-of-sample predictions (e.g., via cross-validation) for the most reliable results.

#### 2. Compute Label Quality Scores

```python
from src.scoring import get_label_quality_scores

scores = get_label_quality_scores(labels, predictions)
# scores[i] is between 0 (likely mislabeled) and 1 (likely correct)
```

#### 3. Identify Images with Label Issues

```python
from src.filtering import find_label_issues

# Boolean mask
issue_mask = find_label_issues(labels, predictions)

# Or get sorted indices (worst first)
issue_indices = find_label_issues(
    labels, predictions, return_indices_ranked_by_score=True
)
```

#### 4. Visualize and Review

```python
from src.visualization import visualize

# Visualize a specific image with annotations (red) and predictions (blue)
visualize(
    "path/to/image.jpg",
    label=labels[idx],
    prediction=predictions[idx],
    class_names={0: "car", 1: "person", 2: "bicycle"},
)
```

### Advanced Options

**Custom aggregation weights** — emphasize specific error types:

```python
scores = get_label_quality_scores(
    labels, predictions,
    aggregation_weights={"overlooked": 0.5, "swap": 0.3, "badloc": 0.2},
)
```

**Per-box scores** — inspect individual box-level issues:

```python
from src.scoring import (
    compute_overlooked_box_scores,
    compute_swap_box_scores,
    compute_badloc_box_scores,
)

overlooked = compute_overlooked_box_scores(labels=labels, predictions=predictions)
swap = compute_swap_box_scores(labels=labels, predictions=predictions)
badloc = compute_badloc_box_scores(labels=labels, predictions=predictions)
```

**Per-class metrics** — identify which classes are most problematic:

```python
from src.visualization import calculate_per_class_metrics

metrics = calculate_per_class_metrics(labels, predictions)
for cls, m in metrics.items():
    print(f"Class {cls}: P={m['average precision']:.3f}, R={m['average recall']:.3f}")
```

### Command-Line Scripts

```bash
# Full analysis with report
python scripts/run_quality_analysis.py \
    --labels data/labels.npy \
    --predictions data/predictions.npy \
    --top-k 20 \
    --output results/scores.npy

# Visualize worst images
python scripts/visualize_issues.py \
    --labels data/labels.npy \
    --predictions data/predictions.npy \
    --images-dir data/images/ \
    --top-k 10 \
    --save-dir results/visualizations/
```

---

## References

- [Cleanlab library](https://github.com/cleanlab/cleanlab) — the original implementation.
- [ObjectLab paper](https://arxiv.org/abs/2309.00832) — the algorithm behind the scoring method.
- [Cleanlab Object Detection Tutorial](https://docs.cleanlab.ai/stable/tutorials/object_detection.html) — official tutorial.

---

## License

This project implements patterns from the [cleanlab](https://github.com/cleanlab/cleanlab) library (AGPLv3). See the original repository for license details.
