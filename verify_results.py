"""Check saved results against each other without re-running slow inference."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def csv_rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


sources = json.loads((ROOT / "image_sources.json").read_text(encoding="utf-8"))
predictions = json.loads((OUT / "predictions.json").read_text(encoding="utf-8"))
environment = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
notebook = json.loads((ROOT / "MSBA503_Computer_Vision.ipynb").read_text(encoding="utf-8"))
comparisons = csv_rows("comparison.csv")
timings = csv_rows("timings.csv")
expected_pairs = {(s["image_id"], m) for s in sources for m in ("YOLOv8n", "Faster R-CNN")}
assert len(sources) == 10
assert {(r["image_id"], r["model"]) for r in comparisons} == expected_pairs
assert len(comparisons) == 20 and len(timings) == 60
for source in sources:
    assert hashlib.sha256((ROOT / "images" / source["filename"]).read_bytes()).hexdigest() == source["sha256"]
    assert (OUT / "annotated" / f"{source['image_id']}_comparison.png").exists()
for row in comparisons:
    detections = predictions[row["image_id"]][row["model"]]
    assert int(row["detection_count"]) == len(detections)
    scores = [d["confidence"] for d in detections]
    assert all(environment["confidence_threshold"] <= score <= 1 for score in scores)
    if scores:
        assert abs(float(row["mean_confidence"]) - statistics.mean(scores)) < 1e-10
    else:
        assert row["mean_confidence"] == ""
    matching = [r for r in timings if (r["image_id"], r["model"]) == (row["image_id"], row["model"])]
    assert {int(r["repeat"]) for r in matching} == {1, 2, 3}
    assert all(float(r["processing_ms"]) > 0 for r in matching)
    assert abs(float(row["median_processing_ms"]) - statistics.median(float(r["processing_ms"]) for r in matching)) < 1e-8
code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
assert all(c["execution_count"] is not None for c in code_cells)
assert not any(o["output_type"] == "error" for c in code_cells for o in c["outputs"])
image_outputs = sum("image/png" in output.get("data", {}) for cell in code_cells for output in cell["outputs"])
assert image_outputs >= 12, f"Expected contact sheet, runtime chart, and 10 prediction pairs; got {image_outputs}"
print(f"PASS: 10 verified photographs, 20 image/model rows, 60 raw timings, {len(code_cells)} executed code cells, and {image_outputs} saved notebook figures.")
