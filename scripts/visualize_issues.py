#!/usr/bin/env python3
"""
Visualize detected label issues in an object detection dataset.

Loads pre-computed quality scores and displays the worst-scored images
with their annotations and predictions overlaid.

Usage:
    python scripts/visualize_issues.py --labels data/labels.npy --predictions data/predictions.npy --images-dir data/images/
    python scripts/visualize_issues.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.rank import get_label_quality_scores, issues_from_scores
from src.visualization.summary import visualize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--labels",
        type=str,
        required=True,
        help="Path to labels .npy file.",
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to predictions .npy file.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        required=True,
        help="Directory containing the dataset images.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of worst-scored images to visualize (default: 5).",
    )
    parser.add_argument(
        "--prediction-threshold",
        type=float,
        default=None,
        help="Hide predictions below this confidence.",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        default=True,
        help="Overlay annotations and predictions on a single image.",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Show annotations and predictions side by side.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save visualizations.",
    )
    args = parser.parse_args()

    labels = np.load(args.labels, allow_pickle=True).tolist()
    predictions = np.load(args.predictions, allow_pickle=True).tolist()
    images_dir = Path(args.images_dir)

    logger.info("Computing quality scores...")
    scores = get_label_quality_scores(labels, predictions, verbose=False)
    worst_indices = issues_from_scores(scores, threshold=1.0)[: args.top_k]

    overlay = not args.side_by_side

    for rank, idx in enumerate(worst_indices):
        logger.info(
            "Visualizing image %d (rank %d, score=%.4f)",
            idx,
            rank + 1,
            scores[idx],
        )

        # Try to find the image file
        image_name = labels[idx].get("image_name", f"{idx}")
        image_path = None
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ""]:
            candidate = images_dir / f"{image_name}{ext}"
            if candidate.exists():
                image_path = str(candidate)
                break

        if image_path is None:
            logger.warning("Could not find image for index %d, skipping.", idx)
            continue

        save_path = None
        if args.save_dir:
            save_dir = Path(args.save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = str(save_dir / f"issue_rank{rank + 1}_idx{idx}.png")

        visualize(
            image_path,
            label=labels[idx],
            prediction=predictions[idx],
            prediction_threshold=args.prediction_threshold,
            overlay=overlay,
            save_path=save_path,
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
