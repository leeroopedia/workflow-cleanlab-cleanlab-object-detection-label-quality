"""
Identify images with annotation errors in object detection datasets.

This module determines which images contain at least one mislabeled,
missing, or badly localized bounding box by thresholding per-box quality
scores against per-class average precision values.
"""

from collections import defaultdict
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.utils.constants import (
    ALPHA,
    AP_SCALE_FACTOR,
    BADLOC_THRESHOLD_FACTOR,
    HIGH_PROBABILITY_THRESHOLD,
    LOW_PROBABILITY_THRESHOLD,
    OVERLOOKED_THRESHOLD_FACTOR,
    SWAP_THRESHOLD_FACTOR,
)
from src.utils.helpers import assert_valid_inputs
from src.scoring.rank import (
    _get_overlap_matrix,
    _get_valid_inputs_for_compute_scores,
    _separate_label,
    _separate_prediction,
    compute_badloc_box_scores,
    compute_overlooked_box_scores,
    compute_swap_box_scores,
    get_label_quality_scores,
    issues_from_scores,
)


def find_label_issues(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    *,
    return_indices_ranked_by_score: bool = False,
    overlapping_label_check: bool = True,
) -> np.ndarray:
    """Identify images that likely contain annotation errors.

    An image is flagged when any of its bounding boxes appear to be:
    missing (overlooked object), annotated with the wrong class (swap),
    or annotated in the wrong location (bad localization).

    Args:
        labels: List of N dicts, each with ``"bboxes"`` and ``"labels"`` keys.
        predictions: List of N per-class prediction arrays.
        return_indices_ranked_by_score: If True, return sorted indices instead
            of a boolean mask.
        overlapping_label_check: Penalize swap scores for overlapping boxes
            with different labels.

    Returns:
        Boolean mask of shape ``(N,)`` (default), or sorted array of issue
        indices if ``return_indices_ranked_by_score`` is True.
    """
    assert_valid_inputs(labels=labels, predictions=predictions, method="objectlab")

    return _find_label_issues(
        labels,
        predictions,
        return_indices_ranked_by_score=return_indices_ranked_by_score,
        overlapping_label_check=overlapping_label_check,
    )


# ---------------------------------------------------------------------------
# Internal implementation
# ---------------------------------------------------------------------------


def _find_label_issues(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    *,
    return_indices_ranked_by_score: bool = True,
    overlapping_label_check: bool = True,
) -> np.ndarray:
    """Core issue-finding logic using per-class AP thresholds."""
    auxiliary_inputs = _get_valid_inputs_for_compute_scores(
        ALPHA, labels, predictions
    )

    per_class_scores = _get_per_class_ap(labels, predictions)
    lab_list = [_separate_label(label)[1] for label in labels]
    pred_list = [_separate_prediction(pred)[1] for pred in predictions]
    pred_thresholds = _process_class_list(pred_list, per_class_scores)
    lab_thresholds = _process_class_list(lab_list, per_class_scores)

    # Overlooked issues
    overlooked_per_box = compute_overlooked_box_scores(
        alpha=ALPHA,
        high_probability_threshold=HIGH_PROBABILITY_THRESHOLD,
        auxiliary_inputs=auxiliary_inputs,
    )
    overlooked_issues = _find_label_issues_per_box(
        overlooked_per_box, pred_thresholds, OVERLOOKED_THRESHOLD_FACTOR
    )
    overlooked_per_image = _pool_box_issues_per_image(overlooked_issues)

    # Bad-location issues
    badloc_per_box = compute_badloc_box_scores(
        alpha=ALPHA,
        low_probability_threshold=LOW_PROBABILITY_THRESHOLD,
        auxiliary_inputs=auxiliary_inputs,
    )
    badloc_issues = _find_label_issues_per_box(
        badloc_per_box, lab_thresholds, BADLOC_THRESHOLD_FACTOR
    )
    badloc_per_image = _pool_box_issues_per_image(badloc_issues)

    # Swap issues
    swap_per_box = compute_swap_box_scores(
        alpha=ALPHA,
        high_probability_threshold=HIGH_PROBABILITY_THRESHOLD,
        overlapping_label_check=overlapping_label_check,
        auxiliary_inputs=auxiliary_inputs,
    )
    swap_issues = _find_label_issues_per_box(
        swap_per_box, lab_thresholds, SWAP_THRESHOLD_FACTOR
    )
    swap_per_image = _pool_box_issues_per_image(swap_issues)

    issues_per_image = overlooked_per_image + badloc_per_image + swap_per_image
    is_issue = issues_per_image > 0

    if return_indices_ranked_by_score:
        scores = get_label_quality_scores(labels, predictions, verbose=False)
        sorted_idx = issues_from_scores(scores, threshold=1.0)
        is_issue_idx = np.where(is_issue)[0]
        sorted_mask = np.isin(sorted_idx, is_issue_idx)
        return sorted_idx[sorted_mask]

    return is_issue


def _find_label_issues_per_box(
    scores_per_box: List[np.ndarray],
    threshold_classes: List[List[float]],
    threshold_factor: float = 1.0,
) -> List[np.ndarray]:
    """Flag individual boxes as issues based on per-class thresholds."""
    issues = []
    for idx, box_scores in enumerate(scores_per_box):
        if len(box_scores) == 0:
            issues.append(np.array([False]))
        else:
            box_scores = box_scores.copy()
            box_scores[np.isnan(box_scores)] = 1.0
            per_box = [
                box_scores[i] <= threshold_classes[idx][i] * threshold_factor
                for i in range(len(box_scores))
            ]
            issues.append(np.array(per_box, dtype=bool))
    return issues


def _pool_box_issues_per_image(
    is_issue_per_box: List[np.ndarray],
) -> np.ndarray:
    """Pool per-box issues to per-image (any box issue => image issue)."""
    result = np.zeros(len(is_issue_per_box))
    for idx, box_issues in enumerate(is_issue_per_box):
        if np.sum(box_issues) > 0:
            result[idx] = 1
    return result


def _process_class_list(
    class_list: List[np.ndarray],
    class_dict: Dict[int, float],
) -> List[List[float]]:
    """Map class indices to their per-class AP scores."""
    return [[class_dict[int(j)] for j in arr] for arr in class_list]


# ---------------------------------------------------------------------------
# Average Precision computation
# ---------------------------------------------------------------------------


def _filter_by_class(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    class_num: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract predictions and labels for a single class."""
    pred_bboxes = [prediction[class_num] for prediction in predictions]
    lab_bboxes = []
    for label in labels:
        gt_inds = label["labels"] == class_num
        lab_bboxes.append(label["bboxes"][gt_inds, :])
    return pred_bboxes, lab_bboxes


def _calculate_tp_fp(
    pred_bboxes: np.ndarray,
    lab_bboxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute TP and FP arrays for one image and one class."""
    num_preds = pred_bboxes.shape[0]
    num_labels = lab_bboxes.shape[0]
    tp = np.zeros((1, num_preds), dtype=np.float32)
    fp = np.zeros((1, num_preds), dtype=np.float32)

    if num_labels == 0:
        fp[...] = 1
        return tp, fp

    ious = _get_overlap_matrix(pred_bboxes, lab_bboxes)
    ious_max = ious.max(axis=1)
    ious_argmax = ious.argmax(axis=1)
    sorted_indices = np.argsort(-pred_bboxes[:, -1])
    is_covered = np.zeros(num_labels, dtype=bool)

    for index in sorted_indices:
        if ious_max[index] >= iou_threshold:
            matching = ious_argmax[index]
            if not is_covered[matching]:
                is_covered[matching] = True
                tp[0, index] = 1
            else:
                fp[0, index] = 1
        else:
            fp[0, index] = 1
    return tp, fp


def _calculate_average_precision(
    recall: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """Compute AP from recall and precision arrays."""
    recall = recall[np.newaxis, :]
    precision = precision[np.newaxis, :]
    ap = np.zeros(1, dtype=np.float32)
    zeros = np.zeros((1, 1), dtype=recall.dtype)
    ones = np.ones((1, 1), dtype=recall.dtype)
    mrec = np.hstack((zeros, recall, ones))
    mpre = np.hstack((zeros, precision, zeros))

    for i in range(mpre.shape[1] - 1, 0, -1):
        mpre[:, i - 1] = np.maximum(mpre[:, i - 1], mpre[:, i])

    idx = np.where(mrec[0, 1:] != mrec[0, :-1])[0]
    ap[0] = np.sum((mrec[0, idx + 1] - mrec[0, idx]) * mpre[0, idx + 1])
    return ap


def _calculate_ap_per_class(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    *,
    iou_threshold: float = 0.5,
) -> List[np.ndarray]:
    """Compute AP for each class at a given IoU threshold."""
    num_classes = len(predictions[0])
    ap_list = []

    for class_num in range(num_classes):
        pred_bboxes, lab_bboxes = _filter_by_class(labels, predictions, class_num)
        tpfp = [
            _calculate_tp_fp(pb, lb, iou_threshold)
            for pb, lb in zip(pred_bboxes, lab_bboxes)
        ]
        true_positives, false_positives = zip(*tpfp)

        num_gts = sum(lb.shape[0] for lb in lab_bboxes)
        all_pred = np.vstack(pred_bboxes)
        sort_inds = np.argsort(-all_pred[:, -1])

        tp = np.hstack(true_positives)[:, sort_inds]
        fp_arr = np.hstack(false_positives)[:, sort_inds]
        tp_cum = np.cumsum(tp, axis=1)
        fp_cum = np.cumsum(fp_arr, axis=1)

        eps = np.finfo(np.float32).eps
        recalls = tp_cum / max(num_gts, eps)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, eps)

        ap = _calculate_average_precision(recalls[0], precisions[0])
        ap_list.append(ap)
    return ap_list


def _get_per_class_ap(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
) -> Dict[int, float]:
    """Compute mean AP across IoU thresholds for each class."""
    iou_thresholds = np.linspace(0.5, 0.95, 10, endpoint=True)
    class_ious: Dict[int, List[float]] = defaultdict(list)

    for threshold in iou_thresholds:
        ap_per_class = _calculate_ap_per_class(
            labels, predictions, iou_threshold=threshold
        )
        for cls_idx, ap in enumerate(ap_per_class):
            class_ious[cls_idx].append(float(np.asarray(ap).item()))

    return {
        cls: float(np.mean(vals)) * AP_SCALE_FACTOR
        for cls, vals in class_ious.items()
    }
