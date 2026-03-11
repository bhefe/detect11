#!/usr/bin/env python3
"""finetune.py

2 stage fine-tuning for small datasets (uses ultralytics yolo api).

stage 1: freeze backbone and train head for ``--freeze-epochs`` epochs
Stage 2: unfreeze and continue training for ``--unfreeze-epochs`` epochs

usage (PowerShell):
    # activate your venv first, then:
    python finetune.py --data data2.yaml --weights runs/train/yolov11_full_run/weights/best.pt

adjust hyperparameters as needed for gpu/cpu and dataset size.
"""
import argparse
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Two-stage fine-tune (freeze head, then unfreeze)")
    p.add_argument('--data', type=str, default='data2.yaml', help='path to data yaml')
    p.add_argument('--weights', type=str, default='yolo11n.pt', help='initial weights (checkpoint .pt)')
    p.add_argument('--freeze-epochs', type=int, default=8, help='epochs to train with frozen backbone')
    p.add_argument('--unfreeze-epochs', type=int, default=22, help='epochs to train after unfreezing')
    p.add_argument('--freeze-layers', type=int, default=10, help='number of layers to freeze (Ultralytics accepts an int)')
    p.add_argument('--batch', type=int, default=8, help='batch size')
    p.add_argument('--imgsz', type=int, default=640, help='image size')
    p.add_argument('--lr-head', type=float, default=1e-4, help='learning rate for head training')
    p.add_argument('--lr-unfreeze', type=float, default=1e-5, help='learning rate for unfreeze training')
    p.add_argument('--project', type=str, default='runs/train', help='Ultralytics project dir')
    p.add_argument('--name', type=str, default='finetune', help='experiment name prefix')
    return p.parse_args()


def main():
    args = parse_args()

    print('Loading model:', args.weights)
    model = YOLO(args.weights)

    # Stage 1: train head with frozen backbone
    print(f"Stage 1: training head for {args.freeze_epochs} epochs (freeze={args.freeze_layers})")
    model.train(
        data=args.data,
        epochs=args.freeze_epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr_head,
        freeze=args.freeze_layers,
        project=args.project,
        name=f"{args.name}_stage1",
        resume=False,
    )

    # Stage 2: unfreeze and fine-tune
    print(f"Stage 2: unfreeze and train for {args.unfreeze_epochs} epochs")
    model.train(
        data=args.data,
        epochs=args.unfreeze_epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr_unfreeze,
        freeze=0,
        project=args.project,
        name=f"{args.name}_stage2",
        resume=True,
    )


if __name__ == '__main__':
    main()
