# %% [markdown]
# # YOLO and Faster R-CNN on ten real photographs
# MSBA 503 Advanced Analytics for AI
#
# This notebook compares pretrained YOLOv8n and Faster R-CNN ResNet-50 FPN.
# It measures processing time, detected classes, counts, and confidence scores.
# By default, this notebook loads the actual saved measurements and figures.
# Set RUN_MODELS to True to deliberately run a new comparison.
# No training is performed. These ten convenience-sampled photographs have no
# manually labeled ground truth, so this is a descriptive comparison, not an
# accuracy benchmark. Review every image and prediction before submission.
#
# Both models receive the same 640 by 640 RGB image, with aspect ratio preserved
# by padding. Both run on CPU, float32, one image at a time, with four PyTorch
# threads, confidence >= 0.50, final NMS IoU 0.50, and at most 100 detections.
# Model-specific normalization and region proposal steps remain different.
# Two warm-up calls per model are excluded. Three calls per image/model are
# timed with perf_counter; the median is the main time statistic. The order
# alternates to reduce order effects. Time includes PIL-to-model conversion,
# model inference, postprocessing, confidence filtering, and Python result
# extraction. Downloads, model loading, image opening, common resize/padding,
# image feature extraction, plotting, and file writing are excluded.

# %%
import os
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / "image_sources.json").exists(), "Run from the project folder after download_images.py."
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache" / "ultralytics")
os.environ["TORCH_HOME"] = str(ROOT / "weights")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

import hashlib
import json
import platform
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import display, Markdown, Image as DisplayImage
from PIL import Image, ImageOps, ImageStat
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import pil_to_tensor
from ultralytics import YOLO

torch.manual_seed(503)
torch.set_num_threads(4)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
# Keep False to display the actual saved measurements without running models.
# Set True only when intentionally collecting a new experiment.
RUN_MODELS = False
CONFIDENCE = 0.50
NMS_IOU = 0.50
IMAGE_SIZE = 640
REPEATS = 3
WARMUPS = 2
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)
(OUTPUT / "annotated").mkdir(exist_ok=True)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.max_rows", 50)
sources = json.loads((ROOT / "image_sources.json").read_text(encoding="utf-8"))
assert len(sources) >= 10
assert len({source["sha256"] for source in sources}) == len(sources)

# %% [markdown]
# ## Image sources and image features
# Each photograph was selected by topic and license before running either
# detector. The manifest records the original source page, original image URL,
# downloaded thumbnail URL, creator, license, and SHA-256 checksum.
# Width and height below describe the downloaded image after EXIF orientation.
# Average brightness is the mean of Pillow's 8-bit grayscale values: 0 is black
# and 255 is white. It is a descriptive pixel statistic, not calibrated luminance.
# Original full-resolution dimensions are also retained in the source manifest.

# %%
prepared_images = {}
image_rows = []
for source in sources:
    path = ROOT / "images" / source["filename"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
    with Image.open(path) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = photo.size
    brightness = ImageStat.Stat(photo.convert("L")).mean[0]
    prepared = ImageOps.pad(photo, (IMAGE_SIZE, IMAGE_SIZE),
                            method=Image.Resampling.BILINEAR, color=(114, 114, 114))
    prepared_images[source["image_id"]] = prepared
    image_rows.append({"image_id": source["image_id"], "topic": source["topic"],
                       "width": width, "height": height,
                       "average_brightness": brightness,
                       "source_page_url": source["source_page_url"]})
image_features = pd.DataFrame(image_rows)
image_features.to_csv(OUTPUT / "image_features.csv", index=False)
display(image_features)
display(pd.DataFrame(sources)[["image_id", "title", "creator", "license", "source_page_url"]])

if RUN_MODELS:
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for ax, source in zip(axes.flat, sources):
        ax.imshow(prepared_images[source["image_id"]])
        ax.set_title(f"{source['image_id']}\n{source['topic']}", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT / "image_contact_sheet.png", dpi=150)
    plt.show()
else:
    display(DisplayImage(filename=str(OUTPUT / "image_contact_sheet.png")))

# %% [markdown]
# ## Load pretrained models
# YOLOv8n is the small nano variant. Faster R-CNN uses a ResNet-50 backbone
# with a feature pyramid network. Both checkpoints were pretrained on COCO's
# 80 object categories. The variants have different capacities; conclusions
# apply to these checkpoints and settings, not every YOLO or Faster R-CNN model.
#
# Sources: [Ultralytics prediction documentation](https://docs.ultralytics.com/modes/predict/)
# and [Torchvision Faster R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html).

# %%
weights_dir = ROOT / "weights"
weights_dir.mkdir(exist_ok=True)
if RUN_MODELS:
    yolo = YOLO(str(weights_dir / "yolov8n.pt"))
    faster_weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    faster = fasterrcnn_resnet50_fpn(
        weights=faster_weights, min_size=IMAGE_SIZE, max_size=IMAGE_SIZE,
        box_score_thresh=CONFIDENCE, box_nms_thresh=NMS_IOU, box_detections_per_img=100,
    ).to("cpu").eval()
    faster_classes = faster_weights.meta["categories"]
else:
    print("Using the existing measured results. No model loading or inference is performed.")



def predict_yolo(photo):
    """Return common dictionaries so the two models are easy to compare."""
    result = yolo.predict(photo, device="cpu", imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                          iou=NMS_IOU, max_det=100, half=False, verbose=False)[0]
    return [{"class": result.names[int(label)], "confidence": float(score),
             "box": [float(value) for value in box]}
            for box, score, label in zip(result.boxes.xyxy.tolist(),
                                          result.boxes.conf.tolist(),
                                          result.boxes.cls.tolist())
            if score >= CONFIDENCE]


def predict_faster(photo):
    tensor = pil_to_tensor(photo).to(dtype=torch.float32) / 255.0
    result = faster([tensor])[0]
    return [{"class": faster_classes[int(label)], "confidence": float(score),
             "box": [float(value) for value in box]}
            for box, score, label in zip(result["boxes"].tolist(),
                                          result["scores"].tolist(),
                                          result["labels"].tolist())
            if score >= CONFIDENCE]


predictors = {"YOLOv8n": predict_yolo, "Faster R-CNN": predict_faster}
if RUN_MODELS:
    with torch.inference_mode():
        for name, predict in predictors.items():
            for _ in range(WARMUPS):
                predict(prepared_images[sources[0]["image_id"]])
            print(f"Warmed up {name}")
    # Ultralytics can change thread count when initializing its predictor.
    torch.set_num_threads(4)
else:
    print("Original experiment: two warm-up calls per model; three timed repeats per image/model.")

# %% [markdown]
# ## Run and time both models
# Keep every raw time measurement. Predictions from the final repeat are saved,
# and repeat-to-repeat equality is checked. The models are in evaluation mode
# with gradients disabled. CPU calls are synchronous, so no GPU synchronization
# is needed. Other applications and power management can still affect timing.

# %%
if RUN_MODELS:
    timing_rows = []
    summary_rows = []
    all_predictions = {}
    with torch.inference_mode():
        for image_index, source in enumerate(sources):
            image_id = source["image_id"]
            photo = prepared_images[image_id]
            previous = {}
            stable = {name: True for name in predictors}
            for repeat in range(REPEATS):
                order = list(predictors)
                if (image_index + repeat) % 2:
                    order.reverse()
                for position, name in enumerate(order, 1):
                    assert torch.get_num_threads() == 4
                    start = time.perf_counter()
                    predictions = predictors[name](photo)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    timing_rows.append({"image_id": image_id, "model": name,
                                        "repeat": repeat + 1, "order_position": position,
                                        "processing_ms": elapsed_ms})
                    if name in previous:
                        stable[name] = stable[name] and predictions == previous[name]
                    previous[name] = predictions
            all_predictions[image_id] = previous
            for name, predictions in previous.items():
                times = [row["processing_ms"] for row in timing_rows
                         if row["image_id"] == image_id and row["model"] == name]
                class_counts = Counter(item["class"] for item in predictions)
                scores = [item["confidence"] for item in predictions]
                summary_rows.append({
                    "image_id": image_id, "model": name,
                    "median_processing_ms": float(np.median(times)),
                    "min_processing_ms": min(times), "max_processing_ms": max(times),
                    "detection_count": len(predictions),
                    "detected_classes": "; ".join(f"{label} ({count})" for label, count in sorted(class_counts.items())),
                    "mean_confidence": float(np.mean(scores)) if scores else None,
                    "confidence_scores": "; ".join(f"{item['class']}: {item['confidence']:.4f}" for item in predictions),
                    "repeat_predictions_identical": stable[name],
                })
            print(f"Completed {image_id}: " + ", ".join(
                f"{row['model']} {row['median_processing_ms']:.1f} ms / {row['detection_count']} detections"
                for row in summary_rows[-2:]), flush=True)

    timings = pd.DataFrame(timing_rows)
    comparison = pd.DataFrame(summary_rows).merge(image_features, on="image_id", validate="many_to_one")
    timings.to_csv(OUTPUT / "timings.csv", index=False)
    comparison.to_csv(OUTPUT / "comparison.csv", index=False)
    (OUTPUT / "predictions.json").write_text(json.dumps(all_predictions, indent=2), encoding="utf-8")
else:
    timings = pd.read_csv(OUTPUT / "timings.csv")
    comparison = pd.read_csv(OUTPUT / "comparison.csv", keep_default_na=False)
    summary_rows = comparison.to_dict("records")
    all_predictions = json.loads((OUTPUT / "predictions.json").read_text(encoding="utf-8"))
    print("Loaded 60 actual timed calls and 20 image/model summaries from the completed experiment.")

display(comparison[["image_id", "model", "median_processing_ms", "detection_count",
                    "detected_classes", "confidence_scores"]].round(3))

# %% [markdown]
# ## Comparison table and measured findings
# Each row below compares the two models on the same image. The confidence
# column is the mean confidence among that model's retained detections in the
# image. All individual scores and boxes are saved in predictions.json and
# comparison.csv. A high mean confidence does not imply high accuracy; scores
# are not calibrated across models. Missing mean confidence means no detection.

# %%
word_table = image_features[["image_id", "topic", "width", "height", "average_brightness"]].copy()
for name, prefix in [("YOLOv8n", "yolo"), ("Faster R-CNN", "faster")]:
    subset = comparison[comparison["model"] == name][[
        "image_id", "median_processing_ms", "detection_count", "mean_confidence", "detected_classes"]]
    subset = subset.rename(columns={col: f"{prefix}_{col}" for col in subset.columns if col != "image_id"})
    word_table = word_table.merge(subset, on="image_id", validate="one_to_one")
word_table.to_csv(OUTPUT / "comparison_for_word.csv", index=False)
display(word_table.round(3))

model_summary = comparison.groupby("model", sort=False).agg(
    mean_image_median_ms=("median_processing_ms", "mean"),
    median_image_median_ms=("median_processing_ms", "median"),
    total_detections=("detection_count", "sum"),
)
model_summary.to_csv(OUTPUT / "model_summary.csv")
display(model_summary.round(3))
ratio = model_summary.loc["Faster R-CNN", "mean_image_median_ms"] / model_summary.loc["YOLOv8n", "mean_image_median_ms"]
display(Markdown(f"The ratio of Faster R-CNN to YOLOv8n mean per-image median time was **{ratio:.2f}**. "
                 "This describes this CPU run; it is not a general speed or accuracy guarantee."))

if RUN_MODELS:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions = np.arange(len(sources))
    ax.bar(positions - 0.2, word_table["yolo_median_processing_ms"], width=0.4, label="YOLOv8n")
    ax.bar(positions + 0.2, word_table["faster_median_processing_ms"], width=0.4, label="Faster R-CNN")
    ax.set_xticks(positions, word_table["image_id"], rotation=45, ha="right")
    ax.set_ylabel("Median processing time (ms; three repeats)")
    ax.set_title("Measured CPU processing time on the same ten photographs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "timing_comparison.png", dpi=160)
    plt.show()
else:
    display(DisplayImage(filename=str(OUTPUT / "timing_comparison.png")))

# %% [markdown]
# ## Inspect the detections
# Boxes are in the shared 640 by 640 padded image coordinate system.
# Each pair below shows both models on the same photograph. Visually inspect
# missed objects, duplicate boxes, incorrect labels, and overlap. Without
# annotated ground truth, these inspections do not produce precision, recall,
# or mAP. Image credits and licenses appear in IMAGE_CREDITS.md and the manifest.

# %%
from matplotlib.patches import Rectangle

if RUN_MODELS:
    for source in sources:
        image_id = source["image_id"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        for ax, name in zip(axes, predictors):
            ax.imshow(prepared_images[image_id])
            for detection in all_predictions[image_id][name]:
                x1, y1, x2, y2 = detection["box"]
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor="lime", linewidth=1.5))
                ax.text(x1, max(10, y1), f"{detection['class']} {detection['confidence']:.2f}",
                        color="white", fontsize=8, va="bottom",
                        bbox={"facecolor": "black", "alpha": 0.65, "pad": 1})
            ax.set_title(f"{image_id} | {name}")
            ax.axis("off")
        # Leave explicit room above square panels so saved titles are not clipped.
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.90, wspace=0.04)
        fig.savefig(OUTPUT / "annotated" / f"{image_id}_comparison.png", dpi=120,
                    bbox_inches="tight", pad_inches=0.15)
        plt.show()
else:
    for source in sources:
        display(DisplayImage(filename=str(OUTPUT / "annotated" / f"{source['image_id']}_comparison.png")))

# %% [markdown]
# ## Validation and reproducibility
# Check that every image/model pair exists, that all confidences meet the
# threshold, that counts match the saved detections, and that recorded times
# are positive. Record runtime versions and checkpoint hashes. No result is
# filled in manually. Re-running the notebook replaces the measured outputs.

# %%
assert len(comparison) == len(sources) * 2
assert len(timings) == len(sources) * 2 * REPEATS
assert not comparison.duplicated(["image_id", "model"]).any()
assert (timings["processing_ms"] > 0).all()
for row in summary_rows:
    detections = all_predictions[row["image_id"]][row["model"]]
    assert len(detections) == row["detection_count"]
    assert all(CONFIDENCE <= item["confidence"] <= 1 for item in detections)
    assert all(0 <= item["box"][0] <= item["box"][2] <= IMAGE_SIZE and
               0 <= item["box"][1] <= item["box"][3] <= IMAGE_SIZE for item in detections)

if RUN_MODELS:
    environment = {
        "run_completed_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "device": "cpu", "dtype": "float32", "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "confidence_threshold": CONFIDENCE, "final_nms_iou": NMS_IOU,
        "input_size": [IMAGE_SIZE, IMAGE_SIZE], "warmup_calls_per_model": WARMUPS,
        "timed_repeats": REPEATS, "max_detections": 100,
        "timing_scope": "Prepared RGB PIL input through model preprocessing, inference, postprocessing and Python result extraction",
        "timing_excludes": "Downloads, loading, image opening, common resize/padding, feature extraction, visualization and file writing",
        "packages": {name: version(name) for name in ["torch", "torchvision", "ultralytics", "numpy", "pandas", "Pillow", "matplotlib", "nbformat", "nbclient"]},
        "checkpoints": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in weights_dir.rglob("*") if path.suffix in (".pt", ".pth")},
        "repeat_predictions_identical": bool(comparison["repeat_predictions_identical"].all()),
    }
    (OUTPUT / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
else:
    environment = json.loads((OUTPUT / "environment.json").read_text(encoding="utf-8"))
    print("Environment and timestamp below describe the original measured run, not this display-only execution.")

display(environment)
print("PASS: image/model coverage, raw timings, confidence thresholds, counts, and box coordinates verified.")

# %% [markdown]
# ## Interpretation and limitations
# Visual review of the saved predictions found a YOLO bed label around the
# outdoor cat scene (image_01) and a Faster R-CNN stop-sign label on the red
# map-pin sculpture (image_09). These apparent false positives illustrate why
# confidence and detection totals should not be interpreted as accuracy.
# Faster R-CNN also detected more bicycles in the crowded cycling scene.
# These are qualitative observations, not a scored ground-truth evaluation.
#
# YOLO is a one-stage detector; Faster R-CNN uses a region proposal stage and
# then classifies proposed regions. The measured timing difference also reflects
# backbone capacity and software implementation, not architecture alone.
# Ten topic-selected photos are too few for broad conclusions, and some were
# created before COCO, so overlap with training data has not been ruled out.
# Resizing can hide small objects. The same confidence cutoff is transparent,
# but it does not make the models' scores equally calibrated. Background load
# and hardware affect timing. More detections may include more false positives;
# fewer may reflect missed objects. No claim of superior accuracy is supported.
#
# Before submission, review all predictions, explain the timing boundary and
# limitations in your own words, add the verified public GitHub URL to the Word
# report, and check the professor's original rubric and course AI-use policy.
