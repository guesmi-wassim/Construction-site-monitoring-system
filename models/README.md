# Model weights

The project uses `yolo26n.pt` by default. Ultralytics downloads this checkpoint on first inference.

To use custom construction-site weights:

1. Train or obtain a compatible Ultralytics detection checkpoint, for example `best.pt`.
2. Copy it into this folder, for example `models/construction_best.pt`.
3. Set `YOLO_MODEL=models/construction_best.pt` in `.env`.
4. Restart the API.

The model's class names are read from the checkpoint. Do not assume that a custom checkpoint contains a class unless it was included in its training dataset.

Training helpers:

```bash
python scripts/train_yolo.py --data data/construction.yaml --base-model yolo26n.pt --epochs 60
python scripts/evaluate_yolo.py --weights runs/construction/yolo_finetune/weights/best.pt --data data/construction.yaml
```

You must provide and correctly annotate the dataset YAML, images and labels yourself. No model accuracy is claimed by this repository before evaluation on an independent test set.
