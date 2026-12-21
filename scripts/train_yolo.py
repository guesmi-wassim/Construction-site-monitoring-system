"""Train a custom YOLO detector using a dataset in Ultralytics YOLO format.

Example:
    python scripts/train_yolo.py --data data/construction.yaml --base-model yolo26n.pt --epochs 60

The dataset and its labels are not bundled with this project. See models/README.md.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a YOLO model for construction-site objects.")
    parser.add_argument("--data", required=True, help="Path to a YOLO dataset YAML file.")
    parser.add_argument("--base-model", default="yolo26n.pt", help="Base checkpoint or local .pt weights.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="", help="For example: 0 for first GPU or cpu.")
    parser.add_argument("--project", default="runs/construction")
    parser.add_argument("--name", default="yolo_finetune")
    args = parser.parse_args()

    dataset = Path(args.data)
    if not dataset.is_file():
        raise SystemExit(f"Dataset YAML not found: {dataset}")
    model = YOLO(args.base_model)
    options = {
        "data": str(dataset),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
    }
    if args.device:
        options["device"] = args.device
    results = model.train(**options)
    print(f"Training finished. Check the run directory: {results.save_dir}")
    print(f"Best weights are usually saved at: {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
