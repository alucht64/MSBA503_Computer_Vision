"""Restore exactly the official checkpoints used in the recorded experiment."""
import hashlib
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = [
    ("weights/yolov8n.pt",
     "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
     "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"),
    ("weights/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
     "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
     "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384"),
]


def main():
    for relative_path, url, expected_hash in CHECKPOINTS:
        path = ROOT / relative_path
        if not path.exists():
            print(f"Downloading {path.name}", flush=True)
            response = requests.get(url, timeout=180)
            response.raise_for_status()
            content = response.content
            if hashlib.sha256(content).hexdigest() != expected_hash:
                raise ValueError(f"Checkpoint download checksum mismatch: {path.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Existing checkpoint checksum mismatch: {path.name}")
        print(f"Verified checkpoint {path.name}", flush=True)


if __name__ == "__main__":
    main()
