#!/usr/bin/env python3
"""
Synthetic demo: demonstrate the object detection label quality workflow
using generated data (no real images or trained model needed).

This creates a small dataset with intentional annotation errors and shows
how the scoring and filtering pipeline detects them.

Usage:
    python examples/synthetic_demo.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.rank import get_label_quality_scores
from src.filtering.filter import find_label_issues


def create_synthetic_dataset(
    num_images: int = 20,
    num_classes: int = 3,
    seed: int = 42,
):
    """Create a synthetic object detection dataset with some label errors.

    Returns:
        labels: List of annotation dicts.
        predictions: List of per-class prediction arrays.
    """
    rng = np.random.RandomState(seed)
    labels = []
    predictions = []

    for i in range(num_images):
        # Generate 1-4 ground truth boxes per image
        num_gt = rng.randint(1, 5)
        bboxes = np.zeros((num_gt, 4))
        gt_labels = np.zeros(num_gt, dtype=int)

        for j in range(num_gt):
            x1, y1 = rng.uniform(0, 400, size=2)
            w, h = rng.uniform(30, 150, size=2)
            bboxes[j] = [x1, y1, x1 + w, y1 + h]
            gt_labels[j] = rng.randint(0, num_classes)

        # Intentionally introduce errors in some images
        if i % 5 == 0 and num_gt > 0:
            # Swap: change a class label to a wrong one
            wrong_class = (gt_labels[0] + 1) % num_classes
            gt_labels[0] = wrong_class

        if i % 7 == 0 and num_gt > 0:
            # Bad localization: shift a box significantly
            bboxes[0] += rng.uniform(30, 80, size=4)

        labels.append({"bboxes": bboxes, "labels": gt_labels})

        # Generate predictions that mostly match ground truth
        per_class_preds = []
        for k in range(num_classes):
            class_boxes = bboxes[gt_labels == k]
            if len(class_boxes) == 0:
                per_class_preds.append(np.empty((0, 5)))
                continue

            # Add confidence scores and small noise to boxes
            preds = np.zeros((len(class_boxes), 5))
            for b, box in enumerate(class_boxes):
                noise = rng.uniform(-5, 5, size=4)
                preds[b, :4] = box + noise
                preds[b, 4] = rng.uniform(0.7, 0.99)
            per_class_preds.append(preds)

        # For images with errors, add a high-confidence prediction for the
        # correct class to help the algorithm detect the issue
        if i % 5 == 0 and num_gt > 0:
            correct_class = (gt_labels[0] - 1) % num_classes
            extra_pred = np.array(
                [[bboxes[0, 0], bboxes[0, 1], bboxes[0, 2], bboxes[0, 3], 0.97]]
            )
            if len(per_class_preds[correct_class]) == 0:
                per_class_preds[correct_class] = extra_pred
            else:
                per_class_preds[correct_class] = np.vstack(
                    [per_class_preds[correct_class], extra_pred]
                )

        # Add some extra high-confidence predictions for overlooked detection
        if i % 4 == 0:
            extra_class = rng.randint(0, num_classes)
            x1, y1 = rng.uniform(0, 400, size=2)
            w, h = rng.uniform(30, 100, size=2)
            extra = np.array([[x1, y1, x1 + w, y1 + h, 0.98]])
            if len(per_class_preds[extra_class]) == 0:
                per_class_preds[extra_class] = extra
            else:
                per_class_preds[extra_class] = np.vstack(
                    [per_class_preds[extra_class], extra]
                )

        predictions.append(per_class_preds)

    return labels, predictions


def main():
    print("=" * 60)
    print("  Object Detection Label Quality - Synthetic Demo")
    print("=" * 60)

    # Step 1: Create synthetic data
    print("\n[Step 1] Creating synthetic dataset...")
    labels, predictions = create_synthetic_dataset(
        num_images=20, num_classes=3
    )
    print(f"  Created {len(labels)} images with {len(predictions[0])} classes")

    # Step 2: Compute label quality scores
    print("\n[Step 2] Computing label quality scores...")
    scores = get_label_quality_scores(
        labels, predictions, verbose=False
    )
    print(f"  Mean score:   {np.mean(scores):.4f}")
    print(f"  Min score:    {np.min(scores):.4f}")
    print(f"  Max score:    {np.max(scores):.4f}")

    # Step 3: Find label issues
    print("\n[Step 3] Finding label issues...")
    issue_mask = find_label_issues(labels, predictions)
    num_issues = int(np.sum(issue_mask))
    print(f"  Found {num_issues} images with label issues")

    # Step 4: Rank and report
    print("\n[Step 4] Ranking images by quality score...")
    ranked_indices = find_label_issues(
        labels, predictions, return_indices_ranked_by_score=True
    )
    print(f"\n  Images ranked by label quality (worst first):")
    print(f"  {'Rank':<6} {'Image':<8} {'Score':<10}")
    print(f"  {'-' * 24}")
    for rank, idx in enumerate(ranked_indices[:10]):
        print(f"  {rank + 1:<6} {idx:<8} {scores[idx]:<10.4f}")

    print("\n" + "=" * 60)
    print("  Demo complete! In a real workflow, you would now:")
    print("  - Visualize the flagged images with their annotations")
    print("  - Review and correct the detected annotation errors")
    print("  - Re-train your model on the cleaned dataset")
    print("=" * 60)


if __name__ == "__main__":
    main()
