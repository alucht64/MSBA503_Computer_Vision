"""Download the ten fixed, visually reviewed photographs in the source manifest."""
import hashlib
import json
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "images"
MANIFEST = ROOT / "image_sources.json"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "MSBA503-Student-Object-Detection/1.0 (educational research)"


def get(url, **kwargs):
    for attempt in range(4):
        response = SESSION.get(url, timeout=90, **kwargs)
        if response.status_code not in (429, 500, 502, 503, 504):
            response.raise_for_status()
            return response
        time.sleep(3 * (attempt + 1))
    response.raise_for_status()


def main():
    DATA.mkdir(exist_ok=True)
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for record in records:
        path = DATA / record["filename"]
        if not path.exists():
            content = get(record["download_url"]).content
            expected = record.get("sha256")
            if expected and hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Source file changed: {record['filename']}")
            path.write_bytes(content)
        with Image.open(path) as photo:
            photo.verify()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if record.get("sha256") and digest != record["sha256"]:
            raise ValueError(f"Image checksum mismatch: {path.name}")
        record["sha256"] = digest
        print(f"Verified {path.name}", flush=True)
    MANIFEST.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    credits = ["# Photograph credits", "",
               "These genuine photographs were selected and visually reviewed before model inference.",
               "The image IDs also identify the corresponding notebook visualizations and files in outputs/annotated.",
               "Original photographs retain the licenses listed below. Image adaptations (resizing, padding,",
               "boxes and labels) are distributed under the same respective source licenses, including ShareAlike.",
               "For the mixed-image contact sheet, each source panel retains its listed license. No endorsement is implied.", ""]
    for record in records:
        credits.extend([f"## {record['image_id']}", "",
                        f"- Title: {record['title']}", f"- Creator: {record['creator']}",
                        f"- Source: [{record['title']}]({record['source_page_url']})",
                        f"- License: [{record['license']}]({record['license_url'] or record['source_page_url']})",
                        f"- Changes: {record['modifications']}",
                        f"- Downloaded file SHA-256: `{record['sha256']}`", ""])
    (ROOT / "IMAGE_CREDITS.md").write_text("\n".join(credits), encoding="utf-8")


if __name__ == "__main__":
    main()
