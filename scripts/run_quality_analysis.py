#!/usr/bin/env python3
"""
Run object detection label quality analysis on a dataset.

This script loads ground-truth annotations and model predictions, then:
1. Computes per-image label quality scores.
2. Identifies images with label issues.
3. Prints a summary report.
4. Optionally visualizes the worst-scored images.

Usage:
    python scripts/run_quality_analysis.py --labels data/labels.npy --predictions data/predictions.npy
    python scripts/run_quality_analysis.py --labels data/labels.npy --predictions data/predictions.npy --top-k 10
    python scripts/run_quality_analysis.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Allow running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.rank import get_label_quality_scores, issues_from_scores
from src.filtering.filter import find_label_issues

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_data(labels_path: str, predictions_path: str):
    """Load labels and predictions from .npy files.

    Expected formats:
        labels: list of dicts with 'bboxes' (N,4) and 'labels' (N,) keys.
        predictions: list of arrays, one per image, with per-class sub-arrays.
    """
    logger.info("Loading labels from %s", labels_path)
    labels = np.load(labels_path, allow_pickle=True).tolist()

    logger.info("Loading predictions from %s", predictions_path)
    predictions = np.load(predictions_path, allow_pickle=True).tolist()

    logger.info(
        "Loaded %d images with %d classes",
        len(labels),
        len(predictions[0]) if predictions else 0,
    )
    return labels, predictions


def print_summary(
    scores: np.ndarray,
    issue_mask: np.ndarray,
    top_k: int = 10,
) -> None:
    """Print a summary of the label quality analysis."""
    num_images = len(scores)
    num_issues = int(np.sum(issue_mask))
    pct_issues = 100.0 * num_issues / num_images if num_images else 0

    print("\n" + "=" * 60)
    print("  Object Detection Label Quality Report")
    print("=" * 60)
    print(f"  Total images analyzed:   {num_images}")
    print(f"  Images with issues:      {num_issues} ({pct_issues:.1f}%)")
    print(f"  Mean quality score:      {np.mean(scores):.4f}")
    print(f"  Median quality score:    {np.median(scores):.4f}")
    print(f"  Min quality score:       {np.min(scores):.4f}")
    print(f"  Max quality score:       {np.max(scores):.4f}")
    print("=" * 60)

    worst_indices = issues_from_scores(scores, threshold=1.0)[:top_k]
    print(f"\n  Top {min(top_k, len(worst_indices))} worst-scored images:")
    print(f"  {'Index':<10} {'Score':<12} {'Has Issue'}")
    print(f"  {'-' * 35}")
    for idx in worst_indices:
        print(
            f"  {idx:<10} {scores[idx]:<12.4f} {'Yes' if issue_mask[idx] else 'No'}"
        )
    print()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--labels",
        type=str,
        required=True,
        help="Path to labels .npy file (list of dicts with 'bboxes' and 'labels').",
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to predictions .npy file (list of per-class arrays).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of worst-scored images to display (default: 10).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save quality scores as .npy file.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Custom threshold for issue detection (default: auto).",
    )
    parser.add_argument(
        "--no-overlap-check",
        action="store_true",
        help="Disable overlapping label check for swap detection.",
    )
    args = parser.parse_args()

    labels, predictions = load_data(args.labels, args.predictions)

    logger.info("Computing label quality scores...")
    scores = get_label_quality_scores(
        labels,
        predictions,
        overlapping_label_check=not args.no_overlap_check,
        verbose=True,
    )

    logger.info("Identifying images with label issues...")
    issue_mask = find_label_issues(
        labels,
        predictions,
        overlapping_label_check=not args.no_overlap_check,
    )

    print_summary(scores, issue_mask, top_k=args.top_k)

    if args.output:
        np.save(args.output, scores)
        logger.info("Saved quality scores to %s", args.output)

    logger.info("Analysis complete.")


if __name__ == "__main__":
    main()
