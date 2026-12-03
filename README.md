# MSBA 503 Computer Vision Comparison

An introductory, reproducible comparison of **pretrained YOLOv8n** and
**Faster R-CNN ResNet-50 FPN (COCO_V1)** on ten genuine photographs.
The project records measured processing times, detected classes, counts,
individual confidence scores, bounding boxes, dimensions, and mean brightness.

Repository: https://github.com/alucht64/MSBA503_Computer_Vision

## Start here

- `MSBA503_Computer_Vision.ipynb`: teaching notebook with executed cells and saved outputs.
- `MSBA503_Comparison_Report.docx`: Word report with comparison tables, explanations, and the repository link.
- `outputs/comparison.csv`: one row per image and model, including all confidence scores.
- `outputs/comparison_for_word.csv`: Pandas-generated side-by-side table.
- `outputs/timings.csv`: every measured repeat, including execution order.
- `outputs/predictions.json`: full-precision scores and boxes in the padded 640 x 640 image coordinates.
- `outputs/model_summary.csv`: measured aggregate results.
- `outputs/image_features.csv`: downloaded image dimensions and grayscale brightness.
- `outputs/annotated/`: ten paired model visualizations.
- `outputs/environment.json`: settings, runtime versions, hardware description, and checkpoint hashes.
- `image_sources.json` and `IMAGE_CREDITS.md`: source URLs, creator attribution, licenses, and image checksums.

## Set up and reproduce

The recorded experiment uses Python 3.13 on Windows and CPU PyTorch. Use a fresh
environment so dependencies do not affect another project. The first run needs
internet access for packages and pretrained weights (several hundred MB).
Images are included with attribution; the downloader can restore missing copies.

In PowerShell, with a working Python 3.13 installation:

```powershell
git clone https://github.com/alucht64/MSBA503_Computer_Vision.git
cd MSBA503_Computer_Vision
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_images.py
.\.venv\Scripts\python.exe download_weights.py
.\.venv\Scripts\python.exe run_notebook.py
.\.venv\Scripts\python.exe verify_results.py
```

If `python` opens the Microsoft Store or fails, replace only the first `python`
with the full path to your installed Python/Anaconda executable. Do not install
packages into the Anaconda base environment. On macOS/Linux, use `python3` and
`.venv/bin/python`; the recorded Windows CPU lock file is not cross-platform.
Install compatible PyTorch wheels for your platform instead.

To explore interactively:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab MSBA503_Computer_Vision.ipynb
```

Run `download_weights.py` before using Jupyter for the first time. Start Jupyter from this project folder. Restart the kernel before running all
cells again. The notebook sets thread counts early in a fresh process.
`run_notebook.py` rebuilds the notebook from the commented `analysis.py` source,
verifies the pinned checkpoints, then executes all code cells using the current Python interpreter. If you edit
the notebook directly, save a separate copy before using the rebuild script.
By default, `RUN_MODELS = False`: the notebook displays the existing measured results
and saved figures without running either detector. To intentionally collect new
measurements, run `python run_notebook.py --rerun-models` using the environment's
Python, or set `RUN_MODELS = True` in the notebook and restart/run all cells.
Only that mode replaces measured results; timing will vary by hardware and load.

The Word report is generated from the saved results:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe build_report.py
```

Open the regenerated document in Word and check page layout. The delivered
report is generated from the same measurements as the notebook, not typed-in
example values. `requirements-lock.txt` captures the actual analysis environment
for more exact dependency restoration on the same platform.

## Experiment design

1. Select and visually inspect ten Wikimedia Commons photographs before inference:
   cat, dog, bus, cyclists, airplane, horse, elephants, giraffe, car, and restaurant meal.
   Selection was by topic and license, not random sampling or model performance.
2. Read and orient the downloaded photos with Pillow. Measure dimensions and
   average grayscale brightness (0 = black; 255 = white) before padding.
3. Preserve aspect ratio and pad each RGB image to 640 x 640 using gray padding.
4. Run both models on CPU in float32 with batch size one, four PyTorch threads,
   one interop thread, confidence >= 0.50, final NMS IoU 0.50, and at most 100 detections.
   Faster R-CNN's min/max size are both 640. Model-specific preprocessing,
   normalization, proposal generation, and internal filtering remain different.
5. Exclude two warm-up calls per model. Perform three timed calls for each image/model
   pair and alternate the model order across images and repeats. Report median
   milliseconds and retain all raw measurements. Save final-repeat predictions
   and check whether predictions were identical across repeats.
6. Include PIL-to-model conversion, inference, postprocessing, threshold filtering,
   and Python result extraction in the timed interval. Exclude downloads, loading,
   image opening, shared resizing/padding, feature extraction, plotting, and saving.

CPU operations are synchronous. This is single-image application processing
latency, not a pure neural-network forward-pass benchmark or throughput test.
The configuration deliberately changes Faster R-CNN's usual image scale; the
measurements describe this shared-resolution experiment, not default-settings performance.

## How to interpret the results

YOLO is a one-stage detector; Faster R-CNN proposes regions and classifies them.
The specific backbones and software also influence the comparison. Consult the
measured tables for the actual outcome; no performance ranking is assumed.

Confidence is a model score, not measured accuracy. Models' scores are not
equally calibrated. More detections can mean more true positives, false positives,
or duplicate predictions. There are no hand-labeled ground-truth boxes, so this
project does **not** measure precision, recall, or mAP and does not establish which
model is more accurate. Ten selected photographs cannot establish general performance.
Training-set overlap was not checked. Small objects can be lost when resizing;
timings depend on background load, CPU settings, and limited repeats.

Review every paired visualization for missed objects and incorrect labels.
Full detection scores are available even when a table shows only mean confidence.
For an image with no detections, the count is zero and mean confidence is missing,
not zero. Box coordinates refer to the padded input, not the original photograph.

## Image and software sources

All ten images are photographs from Wikimedia Commons. The manifest retains each
original source page, full-resolution URL, downloaded thumbnail URL, original
dimensions, retrieval time, and hash. Preserve `IMAGE_CREDITS.md` with image copies
and annotated derivatives. Each photo and its adapted visualization retains its
listed source license; this includes ShareAlike where applicable.

- [Ultralytics prediction documentation](https://docs.ultralytics.com/modes/predict/)
- [Torchvision Faster R-CNN weights and interface](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)
- [Ultralytics licensing](https://www.ultralytics.com/license)
- [Torchvision license](https://github.com/pytorch/vision/blob/main/LICENSE)

Pretrained weights and `.venv` are excluded from Git. Each checkpoint is downloaded
from its upstream provider during the first run and hashed in the environment record.
`download_weights.py` pins the exact source URLs and checksums used in this experiment.

## Assignment review

Codex assisted with project construction, execution, and report preparation.
The student should review the code, predictions, and interpretation; explain the
method in their own words; and follow the professor's rules for AI assistance.
The original assignment PDF was not available during construction. Verify its
rubric, required model variants, timing rules, and submission format before submitting.

This project is contained in its own folder and does not modify SurfCrawler.
