"""Evaluate custom YOLO weights against a labelled YOLO dataset."""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained construction-site YOLO model.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    if not Path(args.weights).is_file():
        raise SystemExit(f"Weights not found: {args.weights}")
    if not Path(args.data).is_file():
        raise SystemExit(f"Dataset YAML not found: {args.data}")
    model = YOLO(args.weights)
    options = {"data": args.data, "imgsz": args.imgsz}
    if args.device:
        options["device"] = args.device
    metrics = model.val(**options)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
