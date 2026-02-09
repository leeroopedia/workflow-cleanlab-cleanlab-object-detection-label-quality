"""
Per-image and per-box label quality scoring using the ObjectLab method.

This module implements the core scoring pipeline from the ObjectLab paper
(https://arxiv.org/abs/2309.00832). It computes three types of per-box
annotation error scores:

- **Overlooked**: A predicted object has no matching annotation.
- **Swap**: An annotated box has the wrong class label.
- **Bad localization**: An annotated box has the right class but poor coordinates.

These per-box scores are pooled (via softmin) into per-image scores, then
combined with configurable weights into a single quality score per image.
"""

import copy
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.constants import (
    ALPHA,
    CUSTOM_SCORE_WEIGHT_BADLOC,
    CUSTOM_SCORE_WEIGHT_OVERLOOKED,
    CUSTOM_SCORE_WEIGHT_SWAP,
    EPSILON,
    EUC_FACTOR,
    HIGH_PROBABILITY_THRESHOLD,
    LABEL_OVERLAP_THRESHOLD,
    LOW_PROBABILITY_THRESHOLD,
    MAX_ALLOWED_BOX_PRUNE,
    TEMPERATURE,
    TINY_VALUE,
)
from src.utils.helpers import (
    assert_valid_aggregation_weights,
    assert_valid_inputs,
    softmin1d,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_label_quality_scores(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    *,
    aggregation_weights: Optional[Dict[str, float]] = None,
    overlapping_label_check: bool = True,
    verbose: bool = True,
) -> np.ndarray:
    """Compute a label quality score for each image in the dataset.

    The score ranges from 0 (likely mislabeled) to 1 (likely correct).

    Args:
        labels: List of N dicts, each with keys ``"bboxes"`` (shape ``(L, 4)``)
            and ``"labels"`` (shape ``(L,)``).
        predictions: List of N arrays. ``predictions[i][k]`` is an
            ``(M, 5)`` array of ``[x1, y1, x2, y2, pred_prob]`` for class ``k``.
        aggregation_weights: Optional dict with keys ``"overlooked"``,
            ``"swap"``, ``"badloc"`` summing to 1.
        overlapping_label_check: Penalize swap score when two nearly identical
            boxes have different class labels.
        verbose: Print pruning info.

    Returns:
        Array of shape ``(N,)`` with per-image quality scores in [0, 1].
    """
    method = "objectlab"
    probability_threshold = 0.0

    assert_valid_inputs(
        labels=labels,
        predictions=predictions,
        method=method,
        threshold=probability_threshold,
    )
    aggregation_weights = _get_aggregation_weights(aggregation_weights)

    return _compute_label_quality_scores(
        labels=labels,
        predictions=predictions,
        method=method,
        threshold=probability_threshold,
        aggregation_weights=aggregation_weights,
        overlapping_label_check=overlapping_label_check,
        verbose=verbose,
    )


def issues_from_scores(
    label_quality_scores: np.ndarray, *, threshold: float = 0.1
) -> np.ndarray:
    """Convert label quality scores to sorted indices of images with issues.

    Args:
        label_quality_scores: Array of shape ``(N,)`` of scores in [0, 1].
        threshold: Scores above this are not considered issues.

    Returns:
        Sorted array of indices whose scores fall at or below the threshold.
    """
    if threshold > 1.0:
        raise ValueError("Threshold should be <= 1.")

    issue_indices = np.argwhere(label_quality_scores <= threshold).flatten()
    issue_vals = label_quality_scores[issue_indices]
    return issue_indices[issue_vals.argsort()]


def compute_overlooked_box_scores(
    *,
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
    alpha: Optional[float] = None,
    high_probability_threshold: Optional[float] = None,
    auxiliary_inputs: Optional[List[Dict[str, Any]]] = None,
) -> List[np.ndarray]:
    """Score each predicted box on how likely the corresponding object was overlooked.

    Returns a list of N arrays, one per image, where each value is a score in
    [0, 1]. Lower scores indicate the predicted box more likely corresponds to
    an overlooked (missing) annotation.

    Args:
        labels: Ground-truth labels.
        predictions: Model predictions.
        alpha: Similarity weight between IoU and distance.
        high_probability_threshold: Confidence threshold for high-confidence boxes.
        auxiliary_inputs: Pre-computed per-image auxiliary data.

    Returns:
        List of N arrays of per-predicted-box overlooked scores.
    """
    alpha, _, high_probability_threshold, _ = _get_valid_subtype_score_params(
        alpha, None, high_probability_threshold, None
    )

    if auxiliary_inputs is None:
        auxiliary_inputs = _get_valid_inputs_for_compute_scores(
            alpha, labels, predictions
        )

    scores_overlooked = []
    for aux in auxiliary_inputs:
        scores = _compute_overlooked_box_scores_for_image(
            alpha=alpha,
            high_probability_threshold=high_probability_threshold,
            **aux,
        )
        scores_overlooked.append(scores)
    return scores_overlooked


def compute_badloc_box_scores(
    *,
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
    alpha: Optional[float] = None,
    low_probability_threshold: Optional[float] = None,
    auxiliary_inputs: Optional[List[Dict[str, Any]]] = None,
) -> List[np.ndarray]:
    """Score each annotated box on how likely its localization is incorrect.

    Returns a list of N arrays, one per image, where each value is a score in
    [0, 1]. Lower scores indicate the annotated box is more likely badly located.

    Args:
        labels: Ground-truth labels.
        predictions: Model predictions.
        alpha: Similarity weight.
        low_probability_threshold: Minimum confidence for considering predictions.
        auxiliary_inputs: Pre-computed per-image auxiliary data.

    Returns:
        List of N arrays of per-annotated-box bad-location scores.
    """
    alpha, low_probability_threshold, _, _ = _get_valid_subtype_score_params(
        alpha, low_probability_threshold, None, None
    )

    if auxiliary_inputs is None:
        auxiliary_inputs = _get_valid_inputs_for_compute_scores(
            alpha, labels, predictions
        )

    scores_badloc = []
    for aux in auxiliary_inputs:
        scores = _compute_badloc_box_scores_for_image(
            alpha=alpha,
            low_probability_threshold=low_probability_threshold,
            **aux,
        )
        scores_badloc.append(scores)
    return scores_badloc


def compute_swap_box_scores(
    *,
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
    alpha: Optional[float] = None,
    high_probability_threshold: Optional[float] = None,
    overlapping_label_check: bool = True,
    auxiliary_inputs: Optional[List[Dict[str, Any]]] = None,
) -> List[np.ndarray]:
    """Score each annotated box on how likely its class label is swapped.

    Returns a list of N arrays, one per image. Lower scores indicate the
    annotated box more likely has its class label confused with another class.

    Args:
        labels: Ground-truth labels.
        predictions: Model predictions.
        alpha: Similarity weight.
        high_probability_threshold: Confidence threshold for high-confidence boxes.
        overlapping_label_check: Penalize boxes that overlap with a different class.
        auxiliary_inputs: Pre-computed per-image auxiliary data.

    Returns:
        List of N arrays of per-annotated-box swap scores.
    """
    alpha, _, high_probability_threshold, _ = _get_valid_subtype_score_params(
        alpha, None, high_probability_threshold, None
    )

    if auxiliary_inputs is None:
        auxiliary_inputs = _get_valid_inputs_for_compute_scores(
            alpha, labels, predictions
        )

    scores_swap = []
    for aux in auxiliary_inputs:
        scores = _compute_swap_box_scores_for_image(
            alpha=alpha,
            high_probability_threshold=high_probability_threshold,
            overlapping_label_check=overlapping_label_check,
            **aux,
        )
        scores_swap.append(scores)
    return scores_swap


def pool_box_scores_per_image(
    box_scores: List[np.ndarray], *, temperature: Optional[float] = None
) -> np.ndarray:
    """Aggregate per-box scores into a single per-image score using softmin.

    Args:
        box_scores: List of N arrays of per-box scores.
        temperature: Softmin temperature. Lower = closer to min pooling.

    Returns:
        Array of shape ``(N,)`` with one aggregated score per image.
    """
    _, _, _, temperature = _get_valid_subtype_score_params(
        None, None, None, temperature
    )
    image_scores = np.empty(len(box_scores))
    for idx, scores in enumerate(box_scores):
        image_scores[idx] = _get_valid_score(scores, temperature=temperature)
    return image_scores


# ---------------------------------------------------------------------------
# Internal helpers — label / prediction separation
# ---------------------------------------------------------------------------


def _separate_label(
    label: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract bboxes and class labels from a label dict."""
    return label["bboxes"], label["labels"]


def _separate_prediction(
    prediction: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract bboxes, class labels, and confidence from a prediction array.

    Handles the common 'single_pred' format where ``prediction[k]`` is an
    (M, 5) array for class k.
    """
    labels_list: List[int] = []
    boxes_list: List[List[float]] = []
    for idx, prediction_class in enumerate(prediction):
        labels_list.extend([idx] * len(prediction_class))
        boxes_list.extend(prediction_class.tolist())
    bboxes = [box[:4] for box in boxes_list]
    pred_probs = [box[-1] for box in boxes_list]
    return np.array(bboxes), np.array(labels_list), np.array(pred_probs)


# ---------------------------------------------------------------------------
# IoU and similarity matrices
# ---------------------------------------------------------------------------


def _get_iou(bb1: Dict[str, Any], bb2: Dict[str, Any]) -> float:
    """Compute IoU between two axis-aligned bounding boxes."""
    x_left = max(bb1["x1"], bb2["x1"])
    y_top = max(bb1["y1"], bb2["y1"])
    x_right = min(bb1["x2"], bb2["x2"])
    y_bottom = min(bb1["y2"], bb2["y2"])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    bb1_area = (bb1["x2"] - bb1["x1"]) * (bb1["y2"] - bb1["y1"])
    bb2_area = (bb2["x2"] - bb2["x1"]) * (bb2["y2"] - bb2["y1"])
    union = float(bb1_area + bb2_area - intersection)
    return intersection / np.clip(union, a_min=EPSILON, a_max=None)


def _mod_coordinates(x: List[float]) -> Dict[str, Any]:
    return {"x1": x[0], "y1": x[1], "x2": x[2], "y2": x[3]}


def _get_overlap(bb1: List[float], bb2: List[float]) -> float:
    return _get_iou(_mod_coordinates(bb1), _mod_coordinates(bb2))


def _get_overlap_matrix(
    bb1_list: np.ndarray, bb2_list: np.ndarray
) -> np.ndarray:
    """Compute pairwise IoU between two sets of boxes."""
    matrix = np.zeros((len(bb1_list), len(bb2_list)))
    for i in range(len(bb1_list)):
        for j in range(len(bb2_list)):
            matrix[i][j] = _get_overlap(bb1_list[i], bb2_list[j])
    return matrix


def _euc_dis(box1: List[float], box2: List[float]) -> float:
    """Compute exponentially-decayed Euclidean distance between box centers."""
    cx1, cy1 = (box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2
    cx2, cy2 = (box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2
    return float(
        np.exp(-np.linalg.norm(np.array([cx1, cy1]) - np.array([cx2, cy2])) * EUC_FACTOR)
    )


def _get_dist_matrix(
    bb1_list: np.ndarray, bb2_list: np.ndarray
) -> np.ndarray:
    """Compute pairwise distance matrix between two sets of boxes."""
    matrix = np.zeros((len(bb1_list), len(bb2_list)))
    for i in range(len(bb1_list)):
        for j in range(len(bb2_list)):
            matrix[i][j] = _euc_dis(bb1_list[i], bb2_list[j])
    return matrix


def _has_overlap(
    bbox_list: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Check which boxes overlap with another box of a different class."""
    iou_matrix = _get_overlap_matrix(bbox_list, bbox_list)
    results = []
    for i in range(len(iou_matrix)):
        is_overlap = False
        for j in range(len(iou_matrix)):
            if i != j and iou_matrix[i][j] >= LABEL_OVERLAP_THRESHOLD:
                if labels[i] != labels[j]:
                    is_overlap = True
        results.append(is_overlap)
    return np.array(results)


# ---------------------------------------------------------------------------
# Auxiliary input computation
# ---------------------------------------------------------------------------


def _get_min_possible_similarity(
    alpha: float,
    predictions: List[np.ndarray],
    labels: List[Dict[str, Any]],
) -> float:
    """Get the minimum non-zero similarity across the whole dataset."""
    min_sim = 1.0
    for prediction, label in zip(predictions, labels):
        lab_bboxes, lab_labels = _separate_label(label)
        pred_bboxes, _, _ = _separate_prediction(prediction)
        iou_matrix = _get_overlap_matrix(lab_bboxes, pred_bboxes)
        dist_matrix = 1 - _get_dist_matrix(lab_bboxes, pred_bboxes)
        sim_matrix = iou_matrix * alpha + (1 - alpha) * (1 - dist_matrix)
        nonzero = sim_matrix[np.nonzero(sim_matrix)]
        if nonzero.size > 0:
            min_sim = min(min_sim, float(np.min(nonzero)))
    return min_sim


def _get_valid_inputs_for_compute_scores_per_image(
    alpha: float,
    *,
    label: Optional[Dict[str, Any]] = None,
    prediction: Optional[np.ndarray] = None,
    pred_labels: Optional[np.ndarray] = None,
    pred_label_probs: Optional[np.ndarray] = None,
    pred_bboxes: Optional[np.ndarray] = None,
    lab_labels: Optional[np.ndarray] = None,
    lab_bboxes: Optional[np.ndarray] = None,
    similarity_matrix: Optional[np.ndarray] = None,
    iou_matrix: Optional[np.ndarray] = None,
    min_possible_similarity: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute or pass through auxiliary inputs for a single image."""
    if lab_labels is None or lab_bboxes is None:
        if label is None:
            raise ValueError("Must provide either label dict or lab_labels/lab_bboxes.")
        lab_bboxes, lab_labels = _separate_label(label)

    if pred_labels is None or pred_label_probs is None or pred_bboxes is None:
        if prediction is None:
            raise ValueError("Must provide either prediction or pred_labels/probs/bboxes.")
        pred_bboxes, pred_labels, pred_label_probs = _separate_prediction(prediction)

    if similarity_matrix is None:
        iou_matrix = _get_overlap_matrix(lab_bboxes, pred_bboxes)
        dist_matrix = 1 - _get_dist_matrix(lab_bboxes, pred_bboxes)
        similarity_matrix = iou_matrix * alpha + (1 - alpha) * (1 - dist_matrix)

    if iou_matrix is None:
        iou_matrix = _get_overlap_matrix(lab_bboxes, pred_bboxes)

    if min_possible_similarity is None:
        nonzero = similarity_matrix[np.nonzero(similarity_matrix)]
        min_possible_similarity = 1.0 if nonzero.size == 0 else float(np.min(nonzero))

    return {
        "pred_labels": pred_labels,
        "pred_label_probs": pred_label_probs,
        "pred_bboxes": pred_bboxes,
        "lab_labels": lab_labels,
        "lab_bboxes": lab_bboxes,
        "similarity_matrix": similarity_matrix,
        "iou_matrix": iou_matrix,
        "min_possible_similarity": min_possible_similarity,
    }


def _get_valid_inputs_for_compute_scores(
    alpha: float,
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Compute auxiliary inputs for all images."""
    if predictions is None or labels is None:
        raise ValueError("Both predictions and labels are required.")

    min_sim = _get_min_possible_similarity(alpha, predictions, labels)
    auxiliary_inputs = []
    for prediction, label in zip(predictions, labels):
        aux = _get_valid_inputs_for_compute_scores_per_image(
            alpha=alpha,
            label=label,
            prediction=prediction,
            min_possible_similarity=min_sim,
        )
        auxiliary_inputs.append(aux)
    return auxiliary_inputs


# ---------------------------------------------------------------------------
# Per-image subtype score computation
# ---------------------------------------------------------------------------


def _get_valid_score(scores_arr: np.ndarray, temperature: float) -> float:
    """Compute softmin over non-NaN scores, returning 1.0 if empty."""
    scores_arr = scores_arr[~np.isnan(scores_arr)]
    if len(scores_arr) > 0:
        return softmin1d(scores_arr, temperature=temperature)
    return 1.0


def _get_valid_subtype_score_params(
    alpha: Optional[float] = None,
    low_probability_threshold: Optional[float] = None,
    high_probability_threshold: Optional[float] = None,
    temperature: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Fill in default constants for any None parameters."""
    return (
        alpha if alpha is not None else ALPHA,
        low_probability_threshold if low_probability_threshold is not None else LOW_PROBABILITY_THRESHOLD,
        high_probability_threshold if high_probability_threshold is not None else HIGH_PROBABILITY_THRESHOLD,
        temperature if temperature is not None else TEMPERATURE,
    )


def _get_aggregation_weights(
    aggregation_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Return validated or default aggregation weights."""
    if aggregation_weights is None:
        return {
            "overlooked": CUSTOM_SCORE_WEIGHT_OVERLOOKED,
            "swap": CUSTOM_SCORE_WEIGHT_SWAP,
            "badloc": CUSTOM_SCORE_WEIGHT_BADLOC,
        }
    assert_valid_aggregation_weights(aggregation_weights)
    return aggregation_weights


def _compute_overlooked_box_scores_for_image(
    alpha: float,
    high_probability_threshold: float,
    pred_labels: np.ndarray,
    pred_label_probs: np.ndarray,
    pred_bboxes: np.ndarray,
    lab_labels: np.ndarray,
    lab_bboxes: np.ndarray,
    similarity_matrix: np.ndarray,
    iou_matrix: np.ndarray,
    min_possible_similarity: float,
) -> np.ndarray:
    """Compute overlooked scores for each predicted box in one image."""
    scores = np.empty(len(pred_labels))
    for iid, k in enumerate(pred_labels):
        if pred_label_probs[iid] < high_probability_threshold or np.any(iou_matrix[:, iid] > 0):
            scores[iid] = np.nan
            continue

        k_similarity = similarity_matrix[lab_labels == k, iid]
        if len(k_similarity) == 0:
            scores[iid] = min_possible_similarity * (1 - pred_label_probs[iid])
        else:
            scores[iid] = k_similarity[np.argmax(k_similarity)]
    return scores


def _compute_badloc_box_scores_for_image(
    alpha: float,
    low_probability_threshold: float,
    pred_labels: np.ndarray,
    pred_label_probs: np.ndarray,
    pred_bboxes: np.ndarray,
    lab_labels: np.ndarray,
    lab_bboxes: np.ndarray,
    similarity_matrix: np.ndarray,
    iou_matrix: np.ndarray,
    min_possible_similarity: float,
) -> np.ndarray:
    """Compute bad-localization scores for each annotated box in one image."""
    scores = np.empty(len(lab_labels))
    for iid, k in enumerate(lab_labels):
        k_pred = pred_label_probs[pred_labels == k]
        k_similarity = similarity_matrix[iid, pred_labels == k]
        k_iou = iou_matrix[iid, pred_labels == k]

        if len(k_pred) == 0 or np.max(k_pred) <= low_probability_threshold:
            scores[iid] = 1.0
            continue

        above_prob = np.where(k_pred > low_probability_threshold)[0]
        above_iou = np.where(k_iou > 0)[0]
        combined = np.intersect1d(above_prob, above_iou)

        k_similarity = k_similarity[combined]
        k_pred = k_pred[combined]
        scores[iid] = float(np.max(k_similarity)) if len(k_pred) > 0 else 1.0
    return scores


def _compute_swap_box_scores_for_image(
    alpha: float,
    high_probability_threshold: float,
    pred_labels: np.ndarray,
    pred_label_probs: np.ndarray,
    pred_bboxes: np.ndarray,
    lab_labels: np.ndarray,
    lab_bboxes: np.ndarray,
    similarity_matrix: np.ndarray,
    iou_matrix: np.ndarray,
    min_possible_similarity: float,
    overlapping_label_check: bool = True,
) -> np.ndarray:
    """Compute swap scores for each annotated box in one image."""
    if overlapping_label_check:
        has_overlap = _has_overlap(lab_bboxes, lab_labels)
    else:
        has_overlap = np.array([False] * len(lab_labels))

    scores = np.empty(len(lab_labels))
    for iid, k in enumerate(lab_labels):
        not_k_idx = np.where(pred_labels != k)[0]
        if has_overlap[iid]:
            scores[iid] = min_possible_similarity
            continue
        if not_k_idx.size == 0 or np.all(
            pred_label_probs[not_k_idx] <= high_probability_threshold
        ):
            scores[iid] = 1.0
            continue

        not_k_pred = pred_label_probs[not_k_idx]
        above_thresh = np.where(not_k_pred > high_probability_threshold)[0]
        not_k_similarity = similarity_matrix[iid, not_k_idx][above_thresh]
        closest = np.argmax(not_k_similarity)
        scores[iid] = max(min_possible_similarity, 1 - not_k_similarity[closest])
    return scores


# ---------------------------------------------------------------------------
# Threshold pruning
# ---------------------------------------------------------------------------


def _get_min_pred_prob(predictions: List[np.ndarray]) -> float:
    """Get the minimum prediction probability across all predictions."""
    pred_probs = [1.0]
    for prediction in predictions:
        for class_prediction in prediction:
            pred_probs.extend(list(class_prediction[:, -1]))
    return float(np.min(pred_probs))


def _prune_by_threshold(
    predictions: List[np.ndarray], threshold: float, verbose: bool = True
) -> List[np.ndarray]:
    """Remove predicted boxes below the confidence threshold."""
    predictions_copy = copy.deepcopy(predictions)
    num_pruned, total = 0, 0
    for i, prediction in enumerate(predictions_copy):
        for j, class_pred in enumerate(prediction):
            filtered = class_pred[class_pred[:, -1] >= threshold]
            if len(class_pred) > 0:
                total += 1
                if len(filtered) == 0:
                    num_pruned += 1
            predictions_copy[i][j] = filtered

    frac_pruned = num_pruned / total if total else 0
    if frac_pruned > MAX_ALLOWED_BOX_PRUNE:
        warnings.warn(
            f"Pruning with threshold={threshold} removes {frac_pruned:.0%} of boxes. "
            "Consider lowering the threshold.",
            UserWarning,
        )
    if verbose:
        print(
            f"Pruning {num_pruned} predictions out of {total} "
            f"with threshold={threshold}."
        )
    return predictions_copy


# ---------------------------------------------------------------------------
# Top-level internal scoring
# ---------------------------------------------------------------------------


def _compute_label_quality_scores(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    *,
    method: str = "objectlab",
    aggregation_weights: Optional[Dict[str, float]] = None,
    threshold: Optional[float] = None,
    overlapping_label_check: bool = True,
    verbose: bool = True,
) -> np.ndarray:
    """Internal: prune predictions and compute subtype-aggregated scores."""
    min_pred_prob = _get_min_pred_prob(predictions)
    aggregation_weights = _get_aggregation_weights(aggregation_weights)

    if threshold is not None:
        predictions = _prune_by_threshold(predictions, threshold, verbose)
    else:
        threshold = min_pred_prob

    if method != "objectlab":
        raise ValueError(f"Invalid method: '{method}'. Use 'objectlab'.")

    return _get_subtype_label_quality_scores(
        labels=labels,
        predictions=predictions,
        aggregation_weights=aggregation_weights,
        overlapping_label_check=overlapping_label_check,
    )


def _get_subtype_label_quality_scores(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    *,
    alpha: Optional[float] = None,
    low_probability_threshold: Optional[float] = None,
    high_probability_threshold: Optional[float] = None,
    temperature: Optional[float] = None,
    aggregation_weights: Optional[Dict[str, float]] = None,
    overlapping_label_check: bool = True,
) -> np.ndarray:
    """Compute per-image scores by aggregating three error subtypes."""
    (
        alpha,
        low_probability_threshold,
        high_probability_threshold,
        temperature,
    ) = _get_valid_subtype_score_params(
        alpha, low_probability_threshold, high_probability_threshold, temperature
    )
    auxiliary_inputs = _get_valid_inputs_for_compute_scores(
        alpha, labels, predictions
    )
    aggregation_weights = _get_aggregation_weights(aggregation_weights)

    overlooked_per_box = compute_overlooked_box_scores(
        alpha=alpha,
        high_probability_threshold=high_probability_threshold,
        auxiliary_inputs=auxiliary_inputs,
    )
    overlooked_per_image = pool_box_scores_per_image(
        overlooked_per_box, temperature=temperature
    )

    badloc_per_box = compute_badloc_box_scores(
        alpha=alpha,
        low_probability_threshold=low_probability_threshold,
        auxiliary_inputs=auxiliary_inputs,
    )
    badloc_per_image = pool_box_scores_per_image(
        badloc_per_box, temperature=temperature
    )

    swap_per_box = compute_swap_box_scores(
        alpha=alpha,
        high_probability_threshold=high_probability_threshold,
        overlapping_label_check=overlapping_label_check,
        auxiliary_inputs=auxiliary_inputs,
    )
    swap_per_image = pool_box_scores_per_image(
        swap_per_box, temperature=temperature
    )

    # Weighted geometric mean in log space
    scores = (
        aggregation_weights["overlooked"] * np.log(TINY_VALUE + overlooked_per_image)
        + aggregation_weights["badloc"] * np.log(TINY_VALUE + badloc_per_image)
        + aggregation_weights["swap"] * np.log(TINY_VALUE + swap_per_image)
    )
    return np.exp(scores)
