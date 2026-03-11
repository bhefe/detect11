#!/usr/bin/env python3
"""
training wrapper using the ultralytics yolo python api
`data.yaml` must be placed in the repo root (or pass its path) describing your `train/`, `val/` splits.
This script performs transfer learning from a pretrained YOLO checkpoint.

eg:
  python train.py --model yolov8n.pt --epochs 50 --batch 16

or cli, use `yolo train ...`.
"""
import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Train a YOLO model on your dataset (YOLO-format data.yaml)")
    p.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    p.add_argument("--model", type=str, default="yolo11n.pt", help="Pretrained model or model file (e.g. yolo11n.pt)")
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    p.add_argument("--batch", type=int, default=4, help="Batch size")
    p.add_argument("--imgsz", type=int, default=640, help="Image size (square) for training)")
    p.add_argument("--device", type=str, default=None, help="Device to use, e.g. 0 or 0,1 or cpu. Leave empty to auto-detect")
    p.add_argument("--project", type=str, default="runs/train", help="Project directory (Ultralytics) to save results")
    p.add_argument("--name", type=str, default="exp", help="Experiment name")
    p.add_argument("--resume", action="store_true", help="Resume training if a checkpoint exists")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        print(f"ERROR: data file not found at '{args.data}'. Make sure your `data.yaml` exists and paths inside it are correct.")
        sys.exit(2)

    try:
        from ultralytics import YOLO
        import torch
    except Exception as e:
        print("Missing dependencies. Install with: pip install -r requirements.txt")
        print(e)
        sys.exit(2)

    print("Using device:")
    if args.device:
        print(f"  device override: {args.device}")
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  auto-detected: {dev}")

    print("Starting training with settings:")
    print(f"  data: {args.data}")
    print(f"  model: {args.model}")
    print(f"  epochs: {args.epochs}")
    print(f"  batch: {args.batch}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  project: {args.project}")
    print(f"  name: {args.name}")

    model = YOLO(args.model)

    # Call the ultralytics training API. This will create `runs/train/{name}` by default.
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
    )

    print("Training finished. Check the results directory for weights, logs, and metrics.")


if __name__ == "__main__":
    main()
