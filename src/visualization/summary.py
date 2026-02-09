"""
Visualization and summary statistics for object detection label quality.

Provides functions to:
- Visualize annotated and predicted bounding boxes on images.
- Compute per-image object counts.
- Analyze class label and bounding box size distributions.
- Calculate per-class precision, recall, and F1 metrics.
"""

import collections
from typing import Any, DefaultDict, Dict, List, Optional, Tuple, Union

import numpy as np

from src.utils.constants import ALPHA, EPSILON, MAX_CLASS_TO_SHOW, TINY_VALUE
from src.utils.helpers import bbox_xyxy_to_xywh
from src.scoring.rank import (
    _get_valid_inputs_for_compute_scores,
    _separate_label,
    _separate_prediction,
)
from src.filtering.filter import _filter_by_class, _calculate_tp_fp


def object_counts_per_image(
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
    *,
    auxiliary_inputs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[int], List[int]]:
    """Return the number of annotated and predicted objects per image.

    Args:
        labels: Ground-truth annotations.
        predictions: Model predictions.
        auxiliary_inputs: Pre-computed auxiliary data (optional).

    Returns:
        Tuple of (annotated_counts, predicted_counts), each a list of length N.
    """
    if auxiliary_inputs is None:
        auxiliary_inputs = _get_valid_inputs_for_compute_scores(
            ALPHA, labels, predictions
        )
    return (
        [len(s["lab_bboxes"]) for s in auxiliary_inputs],
        [len(s["pred_bboxes"]) for s in auxiliary_inputs],
    )


def class_label_distribution(
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
    *,
    auxiliary_inputs: Optional[List[Dict[str, Any]]] = None,
    class_names: Optional[Dict[Any, Any]] = None,
) -> Tuple[Dict[Any, float], Dict[Any, float]]:
    """Return the normalized class distribution of annotations and predictions.

    Args:
        labels: Ground-truth annotations.
        predictions: Model predictions.
        auxiliary_inputs: Pre-computed auxiliary data (optional).
        class_names: Mapping from class index to human-readable name.

    Returns:
        Tuple of (label_distribution, prediction_distribution) dictionaries.
    """
    if auxiliary_inputs is None:
        auxiliary_inputs = _get_valid_inputs_for_compute_scores(
            ALPHA, labels, predictions
        )

    lab_freq: DefaultDict[Any, int] = collections.defaultdict(int)
    pred_freq: DefaultDict[Any, int] = collections.defaultdict(int)
    for sample in auxiliary_inputs:
        _count_class_instances(sample["lab_labels"], lab_freq, class_names)
        _count_class_instances(sample["pred_labels"], pred_freq, class_names)

    return _normalize(lab_freq), _normalize(pred_freq)


def bounding_box_size_distribution(
    labels: Optional[List[Dict[str, Any]]] = None,
    predictions: Optional[List[np.ndarray]] = None,
    *,
    auxiliary_inputs: Optional[List[Dict[str, Any]]] = None,
    class_names: Optional[Dict[Any, Any]] = None,
    sort: bool = False,
) -> Tuple[Dict[Any, List[float]], Dict[Any, List[float]]]:
    """Return bounding box area distributions per class.

    Args:
        labels: Ground-truth annotations.
        predictions: Model predictions.
        auxiliary_inputs: Pre-computed auxiliary data (optional).
        class_names: Mapping from class index to name.
        sort: Sort classes by annotation count (descending).

    Returns:
        Tuple of (label_areas, prediction_areas) dicts mapping class to list of areas.
    """
    if auxiliary_inputs is None:
        auxiliary_inputs = _get_valid_inputs_for_compute_scores(
            ALPHA, labels, predictions
        )

    lab_area: Dict[Any, list] = collections.defaultdict(list)
    pred_area: Dict[Any, list] = collections.defaultdict(list)
    for sample in auxiliary_inputs:
        _compute_bbox_areas(
            sample["lab_labels"], sample["lab_bboxes"], lab_area, class_names
        )
        _compute_bbox_areas(
            sample["pred_labels"], sample["pred_bboxes"], pred_area, class_names
        )

    if sort:
        lab_area = dict(sorted(lab_area.items(), key=lambda x: -len(x[1])))
        pred_area = dict(sorted(pred_area.items(), key=lambda x: -len(x[1])))

    return lab_area, pred_area


def visualize(
    image: Union[str, np.ndarray, Any],
    *,
    label: Optional[Dict[str, Any]] = None,
    prediction: Optional[np.ndarray] = None,
    prediction_threshold: Optional[float] = None,
    overlay: bool = True,
    class_names: Optional[Dict[Any, Any]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Display an image with annotated (red) and predicted (blue) bounding boxes.

    Args:
        image: Path to an image file, numpy array, or PIL Image.
        label: Ground-truth annotation dict for this image.
        prediction: Model prediction array for this image.
        prediction_threshold: Hide predictions below this confidence.
        overlay: If True, overlay both on one image; if False, show side by side.
        class_names: Mapping from class index to name for the legend.
        figsize: Matplotlib figure size.
        save_path: Path to save the figure (supports png, pdf, svg, eps, ps).
        **kwargs: Passed to ``plt.show()``.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError:
        raise ImportError(
            "Visualization requires matplotlib. Install via: pip install matplotlib"
        )

    if isinstance(image, str):
        image = plt.imread(image)

    if prediction is not None:
        pbbox, plabels, pred_probs = _separate_prediction(prediction)
        if prediction_threshold is not None:
            keep = pred_probs > prediction_threshold
            pbbox = pbbox[keep]
            plabels = plabels[keep]

    if label is not None:
        abbox, alabels = _separate_label(label)

    if overlay:
        fig_size = figsize or (8, 5)
        fig, ax = plt.subplots(frameon=False, figsize=fig_size)
        plt.axis("off")
        ax.imshow(image)
        if label is not None:
            _draw_boxes(ax, abbox, alabels, edgecolor="r", linestyle="-")
        if prediction is not None:
            _draw_boxes(ax, pbbox, plabels, edgecolor="b", linestyle="-.")
    else:
        fig_size = figsize or (14, 10)
        fig, axes = plt.subplots(1, 2, frameon=False, figsize=fig_size)
        for a in axes:
            a.axis("off")
            a.imshow(image)
        if label is not None:
            _draw_boxes(axes[0], abbox, alabels, edgecolor="r", linestyle="-")
        if prediction is not None:
            _draw_boxes(axes[1], pbbox, plabels, edgecolor="b", linestyle="-.")

    # Legend
    if label is not None or prediction is not None:
        _add_legend(class_names, label, prediction)

    if save_path:
        allowed = {"png", "pdf", "ps", "eps", "svg"}
        fmt = save_path.rsplit(".", 1)[-1] if "." in save_path else None
        plt.savefig(
            save_path,
            format=fmt if fmt in allowed else None,
            bbox_inches="tight",
            transparent=True,
            pad_inches=0.5,
        )
    plt.show(**kwargs)


def plot_class_distribution(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    class_names: Optional[Dict[Any, Any]] = None,
    **kwargs: Any,
) -> None:
    """Plot pie charts of class frequency in annotations vs predictions.

    Args:
        labels: Ground-truth annotations.
        predictions: Model predictions.
        class_names: Mapping from class index to name.
        **kwargs: Passed to ``plt.show()``.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("Requires matplotlib. Install via: pip install matplotlib")

    lab_dist, pred_dist = class_label_distribution(
        labels, predictions, class_names=class_names
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("Distribution of classes in the dataset")
    for i, d in enumerate([lab_dist, pred_dist]):
        axs[i].pie(d.values(), labels=d.keys(), autopct="%1.1f%%")
        axs[i].set_title("Annotated" if i == 0 else "Predicted")
    plt.show(**kwargs)


def plot_class_size_distributions(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    class_names: Optional[Dict[Any, Any]] = None,
    class_to_show: int = MAX_CLASS_TO_SHOW,
    **kwargs: Any,
) -> None:
    """Plot histograms of bounding box sizes per class.

    Args:
        labels: Ground-truth annotations.
        predictions: Model predictions.
        class_names: Mapping from class index to name.
        class_to_show: Max number of classes to display.
        **kwargs: Passed to ``plt.show()``.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("Requires matplotlib. Install via: pip install matplotlib")

    lab_boxes, pred_boxes = bounding_box_size_distribution(
        labels,
        predictions,
        class_names=class_names,
        sort=class_to_show is not None,
    )

    for i, c in enumerate(lab_boxes.keys()):
        if i >= class_to_show:
            break
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        fig.suptitle(f"Bounding box size distribution for class {c}")
        for j, data in enumerate([lab_boxes, pred_boxes]):
            axs[j].hist(data.get(c, []), bins="auto")
            axs[j].set_xlabel("Box area (pixels)")
            axs[j].set_ylabel("Count")
            axs[j].set_title("Annotated" if j == 0 else "Predicted")
        plt.show(**kwargs)


def calculate_per_class_metrics(
    labels: List[Dict[str, Any]],
    predictions: List[np.ndarray],
    class_names: Optional[Dict[Any, Any]] = None,
) -> Dict[Union[int, str], Dict[str, float]]:
    """Calculate precision, recall, and F1 per class across IoU thresholds.

    Args:
        labels: Ground-truth annotations.
        predictions: Model predictions.
        class_names: Mapping from class index to name.

    Returns:
        Dict mapping class name/index to metrics dict with keys
        ``"average precision"``, ``"average recall"``, ``"average f1"``.
    """
    iou_thresholds = np.linspace(0.5, 0.95, 10, endpoint=True)
    num_classes = len(predictions[0])
    if class_names is None:
        class_names_list = list(range(num_classes))
    else:
        class_names_list = [
            v
            for _, v in sorted(class_names.items(), key=lambda x: int(x[0]))
        ]

    avg = {cn: {"TP": 0.0, "FP": 0.0, "FN": 0.0} for cn in class_names_list}

    for iou_thr in iou_thresholds:
        for class_num in range(num_classes):
            pred_bboxes, lab_bboxes = _filter_by_class(
                labels, predictions, class_num
            )
            for pb, lb in zip(pred_bboxes, lab_bboxes):
                tp, fp = _calculate_tp_fp(pb, lb, iou_thr)
                cn = class_names_list[class_num]
                avg[cn]["TP"] += float(np.sum(tp))
                avg[cn]["FP"] += float(np.sum(fp))
                # FN = unmatched ground truth
                num_matched = int(np.sum(tp))
                avg[cn]["FN"] += float(lb.shape[0] - num_matched)

    num_thresholds = len(iou_thresholds)
    result = {}
    for cn in class_names_list:
        tp = avg[cn]["TP"] / num_thresholds
        fp_val = avg[cn]["FP"] / num_thresholds
        fn = avg[cn]["FN"] / num_thresholds
        precision = tp / (tp + fp_val + TINY_VALUE)
        recall = tp / (tp + fn + TINY_VALUE)
        f1 = 2 * precision * recall / (precision + recall + TINY_VALUE)
        result[cn] = {
            "average precision": precision,
            "average recall": recall,
            "average f1": f1,
        }
    return result


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def _draw_boxes(
    ax: Any,
    bboxes: np.ndarray,
    labels: np.ndarray,
    edgecolor: str = "g",
    linestyle: str = "-",
    linewidth: int = 1,
) -> None:
    """Draw bounding boxes with labels on a matplotlib axis."""
    from matplotlib.patches import Rectangle

    for bbox, label in zip(bboxes, labels):
        xywh = bbox_xyxy_to_xywh(bbox.tolist())
        if xywh is None:
            continue
        x, y, w, h = xywh
        rect = Rectangle(
            (x, y),
            w,
            h,
            linewidth=linewidth,
            linestyle=linestyle,
            edgecolor=edgecolor,
            facecolor="none",
        )
        ax.add_patch(rect)

        cx = x + 10 if edgecolor == "r" else x + w - 10
        cy = y + 12
        ann = ax.annotate(
            str(int(label)),
            (cx, cy),
            fontsize=8,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
        )
        ann.set_bbox(
            dict(facecolor=edgecolor, alpha=0.35, edgecolor=edgecolor, pad=2)
        )


def _add_legend(
    class_names: Optional[Dict[Any, Any]],
    label: Optional[Dict[str, Any]],
    prediction: Optional[np.ndarray],
) -> None:
    """Add a legend to the current matplotlib figure."""
    import matplotlib.pyplot as plt

    colors = ["black"]
    markers: list = [None]
    texts = [r"$\bf{Legend}$"]

    if label is not None:
        colors.append("red")
        markers.append("s")
        texts.append("given label")
    if prediction is not None:
        colors.append("blue")
        markers.append("s")
        texts.append("predicted label")

    if class_names:
        colors += ["black"] * (1 + min(len(class_names), MAX_CLASS_TO_SHOW))
        markers += [None] + [f"${k}$" for k in class_names.keys()]
        texts += [r"$\bf{classes}$"] + list(class_names.values())

    handles = [
        plt.plot([], [], marker=m, color=c, ls="none")[0]
        for m, c in zip(markers, colors)
    ]
    plt.legend(
        handles,
        texts,
        bbox_to_anchor=(1.04, 0.05),
        loc="lower left",
        borderaxespad=0,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _count_class_instances(
    labels: np.ndarray,
    freq: DefaultDict[Any, int],
    class_names: Optional[Dict[Any, Any]] = None,
) -> None:
    for cl in labels:
        if class_names is not None:
            cl = class_names[str(cl)]
        freq[cl] += 1


def _compute_bbox_areas(
    labels: np.ndarray,
    boxes: np.ndarray,
    area_dict: Dict[Any, list],
    class_names: Optional[Dict[Any, Any]] = None,
) -> None:
    for cl, bbox in zip(labels, boxes):
        if class_names is not None:
            if str(cl) not in class_names:
                continue
            cl = class_names[str(cl)]
        area_dict[cl].append(float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))


def _normalize(freq: DefaultDict[Any, int]) -> Dict[Any, float]:
    total = sum(freq.values())
    return {k: round(v / (total + EPSILON), 2) for k, v in freq.items()}
