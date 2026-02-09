"""
Constants used throughout the object detection label quality workflow.

These values control the sensitivity and behavior of the ObjectLab scoring algorithm.
See the cleanlab paper (https://arxiv.org/abs/2309.00832) for details on how these
parameters affect label quality estimation.
"""

# Small numeric constants
EPSILON: float = 1e-6
"""Small value to prevent division by zero."""

TINY_VALUE: float = 1e-100
"""Very small value used for log-space clipping."""

# Similarity computation
ALPHA: float = 0.9
"""Weight between IoU and Euclidean distance for the similarity matrix.
Higher alpha means IoU is weighted more heavily over distance."""

EUC_FACTOR: float = 0.1
"""Controls how rapidly Euclidean distance between box centers decays.
Increasing this makes distances go to zero more rapidly."""

# Probability thresholds
LOW_PROBABILITY_THRESHOLD: float = 0.5
"""Minimum predicted probability for a box to be considered when computing
badly-located scores."""

HIGH_PROBABILITY_THRESHOLD: float = 0.95
"""Minimum predicted probability for a box to be considered high-confidence
when computing overlooked and swapped scores."""

# Softmin pooling
TEMPERATURE: float = 0.1
"""Temperature for softmin pooling of per-box scores into per-image scores.
Lower temperature = closer to min pooling. Higher = closer to mean pooling."""

# Overlap detection
LABEL_OVERLAP_THRESHOLD: float = 0.95
"""Minimum IoU for two boxes to be considered overlapping, used to detect
conflicting annotations (same box labeled with different classes)."""

MAX_ALLOWED_BOX_PRUNE: float = 0.97
"""Maximum fraction of boxes that can be pruned by a threshold before a warning
is issued. Pruning too many boxes degrades quality estimates."""

# Default aggregation weights for combining sub-scores
CUSTOM_SCORE_WEIGHT_OVERLOOKED: float = 1 / 3
"""Weight for overlooked object scores in the aggregate image quality score."""

CUSTOM_SCORE_WEIGHT_SWAP: float = 1 / 3
"""Weight for class-swap scores in the aggregate image quality score."""

CUSTOM_SCORE_WEIGHT_BADLOC: float = 1 / 3
"""Weight for bad-localization scores in the aggregate image quality score."""

# Issue filtering thresholds
OVERLOOKED_THRESHOLD_FACTOR: float = 0.8
"""Scale factor for the per-class AP threshold used to flag overlooked issues."""

BADLOC_THRESHOLD_FACTOR: float = 0.8
"""Scale factor for the per-class AP threshold used to flag bad-location issues."""

SWAP_THRESHOLD_FACTOR: float = 0.8
"""Scale factor for the per-class AP threshold used to flag swap issues."""

AP_SCALE_FACTOR: float = 0.25
"""Scale factor applied to per-class average precision for thresholding."""

# Visualization
MAX_CLASS_TO_SHOW: int = 10
"""Maximum number of classes to display in the visualization legend."""
