"""
Helper functions for object detection label quality analysis.

Includes numeric utilities, bounding box transformations, and input validation.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.constants import EPSILON


def softmax(
    x: np.ndarray,
    temperature: float = 1.0,
    axis: Optional[int] = None,
    shift: bool = False,
) -> np.ndarray:
    """Compute softmax with optional temperature scaling.

    Args:
        x: Input array.
        temperature: Temperature scaling parameter. Higher values produce
            softer distributions.
        axis: Axis along which to compute softmax.
        shift: If True, subtract the max before exponentiating to avoid overflow.

    Returns:
        Softmax probabilities with the same shape as the input.
    """
    x = x / max(temperature, EPSILON)
    if shift:
        x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def softmin1d(
    scores: np.ndarray, temperature: float = 0.99, axis: int = 0
) -> float:
    """Compute a soft minimum over a 1-D array of scores.

    This uses softmax on the negated scores to produce a differentiable
    approximation to the minimum function. Lower temperature makes the
    result closer to the hard minimum.

    Args:
        scores: 1-D array of numeric scores.
        temperature: Controls sharpness. Lower = closer to true min.
        axis: Axis along which to compute.

    Returns:
        The softmin value (a scalar).
    """
    scores = np.array(scores)
    softmax_scores = softmax(
        x=-1 * scores, temperature=temperature, axis=axis, shift=True
    )
    return float(np.dot(softmax_scores, scores))


def bbox_xyxy_to_xywh(bbox: List[float]) -> Optional[List[float]]:
    """Convert a bounding box from [x1, y1, x2, y2] to [x, y, width, height].

    Args:
        bbox: Bounding box in [x1, y1, x2, y2] format.

    Returns:
        Bounding box in [x, y, w, h] format, or None if input has wrong length.
    """
    if len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        return [x1, y1, x2 - x1, y2 - y1]
    return None


def assert_valid_inputs(
    labels: List[Dict[str, Any]],
    predictions: List[Any],
    method: Optional[str] = None,
    threshold: Optional[float] = None,
) -> None:
    """Validate that labels and predictions are in the expected format.

    Args:
        labels: List of N label dictionaries with 'bboxes' and 'labels' keys.
        predictions: List of N prediction arrays.
        method: Scoring method name (must be 'objectlab' if provided).
        threshold: Probability threshold (must be <= 1.0 if provided).

    Raises:
        ValueError: If any input format is invalid.
    """
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels and predictions length must match. "
            f"len(labels) == {len(labels)}, len(predictions) == {len(predictions)}."
        )

    if not isinstance(labels[0], dict):
        raise ValueError(
            f"labels must be a list of dicts, got list of {type(labels[0])}."
        )

    if not isinstance(predictions[0], (list, np.ndarray)):
        raise ValueError(
            f"predictions must be a list or np.ndarray, got {type(predictions[0])}."
        )

    if not predictions[0][0].shape[1] == 5:
        raise ValueError(
            "Each prediction class array must have 5 columns: "
            "[x1, y1, x2, y2, pred_prob]."
        )

    valid_methods = ["objectlab"]
    if method is not None and method not in valid_methods:
        raise ValueError(
            f"'{method}' is not a valid scoring method. "
            f"Valid methods: {valid_methods}"
        )

    if threshold is not None and threshold > 1.0:
        raise ValueError("Threshold must be <= 1.0.")


def assert_valid_aggregation_weights(
    aggregation_weights: Dict[str, float],
) -> None:
    """Validate that aggregation weights are non-negative and sum to 1.

    Args:
        aggregation_weights: Dictionary with keys 'overlooked', 'swap', 'badloc'.

    Raises:
        ValueError: If weights are negative or don't sum to 1.
    """
    weights = np.array(list(aggregation_weights.values()))
    if not np.isclose(np.sum(weights), 1.0) or np.min(weights) < 0.0:
        raise ValueError(
            "Aggregation weights must be non-negative and sum to 1.0."
        )
