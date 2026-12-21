# Model notes

## Default model

The default checkpoint is `yolo26n.pt`. It is a lightweight general-purpose detector. Its available classes depend on the checkpoint; the stock COCO model recognizes generic classes such as person and truck, not all construction machines or PPE categories.

## Custom construction model

For excavators, dump trucks, bulldozers, cranes, helmets, vests and similar classes, train or obtain a checkpoint whose dataset explicitly contains those classes. Put the checkpoint under `models/` and set `YOLO_MODEL=models/your_weights.pt` in `.env`.

The class names are read from the selected weights. The application does not create or simulate missing classes.

Training scripts are provided in `scripts/`, but no labelled dataset is bundled. Keep a separate test set and report precision, recall and mAP only after running the evaluation script.

## Tracking

Video uses Ultralytics tracking with `persist=True` and `bytetrack.yaml`. A detector instance is created per analysis so that track state is not shared between unrelated videos.

## Licences

Check the current Ultralytics code/weights licence and the dataset licence before commercial distribution. Dataset, code, and model-weight licences are separate questions.
