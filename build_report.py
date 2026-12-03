"""Create the Word report from measured CSV/JSON outputs; never invent values."""
import csv
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
REPO_URL = "https://github.com/alucht64/MSBA503_Computer_Vision"


def read_csv(name):
    with (OUTPUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def hyperlink(paragraph, text, url):
    relationship = paragraph.part.relate_to(
        url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    props.append(color)
    run.append(props)
    content = OxmlElement("w:t")
    content.text = text
    run.append(content)
    link.append(run)
    paragraph._p.append(link)


def table(document, headers, rows, widths):
    result = document.add_table(rows=1, cols=len(headers))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for col, width in zip(result.columns, widths):
        col.width = Inches(width)
    for cell, value in zip(result.rows[0].cells, headers):
        cell.text = value
    repeat = OxmlElement("w:tblHeader")
    result.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        for cell, value in zip(result.add_row().cells, values):
            cell.text = str(value)
    for index, row in enumerate(result.rows):
        cant_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cant_split)
        for col_index, (cell, width) in enumerate(zip(row.cells, widths)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            props = cell._tc.get_or_add_tcPr()
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "DCE6F1" if index == 0 else "FFFFFF")
            props.append(shading)
            margins = OxmlElement("w:tcMar")
            for side in ("top", "left", "bottom", "right"):
                margin = OxmlElement("w:" + side)
                margin.set(qn("w:w"), "70")
                margin.set(qn("w:type"), "dxa")
                margins.append(margin)
            props.append(margins)
            borders = OxmlElement("w:tcBorders")
            for side in ("top", "left", "bottom", "right"):
                border = OxmlElement("w:" + side)
                border.set(qn("w:val"), "single")
                border.set(qn("w:sz"), "4")
                border.set(qn("w:color"), "D9D9D9")
                borders.append(border)
            props.append(borders)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_index == 1 else WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(9)
                    run.font.bold = index == 0
    document.add_paragraph().paragraph_format.space_after = Pt(0)
    return result


def main():
    summary = {row["model"]: row for row in read_csv("model_summary.csv")}
    rows = read_csv("comparison_for_word.csv")
    comparisons = read_csv("comparison.csv")
    sources = json.loads((ROOT / "image_sources.json").read_text(encoding="utf-8"))
    predictions = json.loads((OUTPUT / "predictions.json").read_text(encoding="utf-8"))
    environment = json.loads((OUTPUT / "environment.json").read_text(encoding="utf-8"))
    yolo_ms = float(summary["YOLOv8n"]["mean_image_median_ms"])
    faster_ms = float(summary["Faster R-CNN"]["mean_image_median_ms"])
    ratio = faster_ms / yolo_ms
    run_time = datetime.fromisoformat(environment['run_completed_utc']).astimezone(ZoneInfo('America/Los_Angeles'))
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.65)
    section.left_margin = section.right_margin = Inches(0.65)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2"):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.color.rgb = RGBColor(0, 0, 0)
        # Remove the default template's decorative title border.
        for border in list(style.element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.05
    doc.styles["Title"].font.size = Pt(23)
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(10)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(6)
    doc.core_properties.title = "YOLO and Faster R CNN Object Detection Comparison"
    doc.core_properties.subject = "MSBA 503 measured pretrained model comparison"
    doc.core_properties.author = ""
    doc.add_paragraph("YOLO and Faster R CNN\nObject Detection Comparison", "Title")
    doc.add_paragraph("MSBA 503 Advanced Analytics for AI", "Subtitle")
    doc.add_paragraph(
        f"On ten real photographs, YOLOv8n averaged {yolo_ms:.1f} ms and Faster R-CNN averaged "
        f"{faster_ms:.1f} ms across per-image median processing times. The Faster R-CNN to YOLOv8n "
        f"time ratio was {ratio:.2f}. This experiment describes speed and predictions under one CPU "
        "configuration; it does not establish which model is more accurate.")
    p = doc.add_paragraph("GitHub repository: ")
    hyperlink(p, "alucht64/MSBA503_Computer_Vision", REPO_URL)
    doc.add_heading("Part A i Model comparison", 1)
    doc.add_paragraph(
        f"Both pretrained detectors processed the same ten photographs at a confidence threshold of 0.50. "
        f"YOLOv8n averaged {yolo_ms:.1f} ms per image and Faster R-CNN averaged {faster_ms:.1f} ms, with "
        f"{summary['YOLOv8n']['total_detections']} and {summary['Faster R-CNN']['total_detections']} detections respectively. "
        "These results compare processing time and predictions; without labeled ground truth, they do not establish an accuracy ranking.")
    doc.add_heading("Method", 1)
    doc.add_paragraph(
        "The models were pretrained YOLOv8n and Torchvision Faster R-CNN ResNet-50 FPN with "
        "COCO_V1 weights. Both used CPU float32 inference, four PyTorch threads, one image per call, "
        "confidence at least 0.50, final nonmaximum suppression IoU 0.50, and at most 100 detections. "
        "Each photo was resized with its aspect ratio preserved and padded to 640 by 640 pixels. "
        "Faster R-CNN was configured to keep that size; model-specific normalization and proposals differed.")
    doc.add_paragraph(
        "After two excluded warm-up calls per model, three calls per image/model were timed with perf_counter; "
        "model order alternated. Timing included input conversion, inference, postprocessing and extraction, "
        "but excluded downloads, loading, shared image preparation, feature extraction, plotting and saving.")
    doc.add_heading("Measured comparison", 1)
    numeric_rows = []
    for row in rows:
        numeric_rows.append([row["image_id"].replace("image_", ""),
                             f"{float(row['yolo_median_processing_ms']):.1f}", row["yolo_detection_count"],
                             f"{float(row['yolo_mean_confidence']):.3f}" if row["yolo_mean_confidence"] else "None",
                             f"{float(row['faster_median_processing_ms']):.1f}", row["faster_detection_count"],
                             f"{float(row['faster_mean_confidence']):.3f}" if row["faster_mean_confidence"] else "None"])
    table(doc, ["Image", "YOLO\nms", "YOLO\ncount", "YOLO\nmean conf.",
                "Faster\nms", "Faster\ncount", "Faster\nmean conf."], numeric_rows,
          [0.55, 1.05, 0.9, 1.15, 1.05, 0.95, 1.15])
    doc.add_paragraph("Times are medians of three calls. Mean confidence summarizes retained detections; "
                      "it is not an accuracy score. All individual scores are saved in the notebook and comparison.csv.")

    doc.add_heading("Detected classes and confidence ranges", 1).paragraph_format.page_break_before = True
    doc.add_paragraph("Numbers in parentheses are detection counts per class. Ranges show the lowest and "
                      "highest retained confidence per image and model. Counts and predictions use the final repeat.")
    class_rows = []
    for row in comparisons:
        scores = [item["confidence"] for item in predictions[row["image_id"]][row["model"]]]
        class_rows.append([row["image_id"].replace("image_", ""), row["model"],
                           row["detected_classes"] or "No detections",
                           f"{min(scores):.3f} to {max(scores):.3f}" if scores else "None"])
    table(doc, ["Image", "Model", "Detected classes and counts", "Confidence range"], class_rows,
          [0.5, 1.2, 3.9, 1.3])
    doc.add_paragraph(
        f"Across the ten images, YOLOv8n returned {summary['YOLOv8n']['total_detections']} detections and "
        f"Faster R-CNN returned {summary['Faster R-CNN']['total_detections']}. More detections can represent "
        "additional true objects, false positives, or duplicates. These totals do not rank accuracy.")

    doc.add_heading("Part A ii Image characteristics", 1).paragraph_format.page_break_before = True
    doc.add_paragraph(
        "Pillow extracted each downloaded photograph's width and height after applying its EXIF orientation. "
        "Average brightness was calculated as the mean of grayscale pixel values from 0 for black to 255 for white, "
        "before resizing and padding. These features describe the input images and provide context for comparing detections.")
    topics = ["Cat", "Dog", "Bus", "Cyclists", "Airplane", "Horse", "Elephants", "Giraffe", "Car", "Restaurant meal"]
    feature_rows = [[row["image_id"].replace("image_", ""), topic,
                     f"{row['width']} x {row['height']}", f"{float(row['average_brightness']):.1f}"]
                    for row, topic in zip(rows, topics)]
    table(doc, ["Image", "Subject", "Width x height in pixels", "Mean brightness"], feature_rows,
          [0.55, 2.25, 2.5, 1.6])
    doc.add_paragraph("Dimensions describe the downloaded photos after EXIF orientation. Brightness is the mean "
                      "of Pillow grayscale pixel values from 0 to 255, measured before padding. The original "
                      "full-resolution sizes are recorded in image_sources.json.")
    doc.add_heading("Interpretation", 1)
    doc.add_paragraph(
        "YOLO predicts objects in one stage, while Faster R-CNN proposes candidate regions and then classifies "
        "them. Model size and implementation also affect runtime. The chosen nano YOLO and ResNet-50 Faster "
        "R-CNN have different capacities, so this is a comparison of specific pretrained systems.")
    doc.add_paragraph(
        "Confidence values express model scores for retained predictions. A 0.90 confidence is not evidence "
        "that 90 percent of detections are correct. Scores are not calibrated across these models, and a shared "
        "threshold does not make their operating points equivalent.")
    doc.add_paragraph(
        "Visual inspection found a YOLO bed label around the outdoor cat scene and a Faster R-CNN "
        "stop-sign label on the red map-pin sculpture beside the car. These apparent false positives "
        "show why detection totals and confidence cannot substitute for measured accuracy.")
    doc.add_heading("Limitations", 1)
    doc.add_paragraph(
        "The ten photos were selected by topic and license rather than sampled randomly. No ground-truth "
        "boxes were created, and overlap with training images was not checked. Precision, recall, and mAP "
        "therefore were not measured. Resizing can obscure small objects. Background applications, CPU "
        "power settings, and the small number of repeats limit timing generalization. The saved side-by-side "
        "visualizations support review of mistakes but do not replace a labeled evaluation.")

    doc.add_heading("Sources and reproducibility", 1).paragraph_format.page_break_before = True
    doc.add_paragraph("The notebook contains saved code outputs, all individual confidence scores, the source "
                      "table, a runtime chart, and ten paired prediction visualizations. The repository also "
                      "includes raw repeat timings, full bounding boxes, image checksums, dependency versions, "
                      "and instructions for rerunning the experiment.")
    doc.add_paragraph(f"Runtime: Python {environment['python']}; PyTorch {environment['packages']['torch']}; "
                      f"Torchvision {environment['packages']['torchvision']}; Ultralytics "
                      f"{environment['packages']['ultralytics']}. Run completed {run_time.strftime('%B %d, %Y at %I:%M %p %Z')}.")
    doc.add_heading("Original photograph pages", 1)
    doc.add_paragraph("Each link identifies the source photograph. Creator names, licenses, direct image URLs, "
                      "and modification notices are retained in IMAGE_CREDITS.md and image_sources.json.")
    for source, topic in zip(sources, topics):
        p = doc.add_paragraph()
        hyperlink(p, f"{source['image_id'].replace('image_', '')}  {topic}", source["source_page_url"])
        p.add_run(f"  |  {source['license']}")
    doc.add_heading("Model documentation", 1)
    p = doc.add_paragraph()
    hyperlink(p, "Ultralytics prediction settings", "https://docs.ultralytics.com/modes/predict/")
    p = doc.add_paragraph()
    hyperlink(p, "Torchvision Faster R-CNN ResNet-50 FPN", "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html")
    doc.save(ROOT / "MSBA503_Comparison_Report.docx")
    print("Created MSBA503_Comparison_Report.docx from measured outputs.")


if __name__ == "__main__":
    main()
