"""Train CheckerLatticeNet on the synthetic single-face dataset."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vision.data import build_loader
from vision.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(PROJECT_DIR / "data" / "cube_faces_synthetic_30k_v3"))
    parser.add_argument("--out-dir", default=str(PROJECT_DIR / "ckpt" / "vision_v3"))
    parser.add_argument("--log-dir", default=str(PROJECT_DIR / "logs" / "vision_v3"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--resume", default="")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def accuracy_stats(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    predictions = logits.argmax(dim=-1)
    cell_correct = (predictions == targets).sum().item()
    cell_total = targets.numel()
    face_correct = (predictions == targets).all(dim=1).sum().item()
    return cell_correct / max(cell_total, 1), face_correct / max(targets.shape[0], 1)


@torch.inference_mode()
def evaluate(model: nn.Module, loader, criterion, device: torch.device) -> dict:
    model.eval()
    loss_sum = 0.0
    cell_correct = 0
    face_correct = 0
    total = 0
    started = time.time()
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits.reshape(-1, 6), targets.reshape(-1))
        predictions = logits.argmax(dim=-1)
        batch = targets.shape[0]
        loss_sum += loss.item() * batch
        cell_correct += (predictions == targets).sum().item()
        face_correct += (predictions == targets).all(dim=1).sum().item()
        total += batch
    return {
        "loss": loss_sum / max(total, 1),
        "cell_acc": cell_correct / max(total * 9, 1),
        "face_acc": face_correct / max(total, 1),
        "seconds": time.time() - started,
        "n": total,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader = build_loader(
        args.data_root, "train", args.image_size, args.batch_size, args.workers, True
    )
    val_loader = build_loader(
        args.data_root, "val", args.image_size, args.batch_size, args.workers, False
    )
    test_loader = build_loader(
        args.data_root, "test", args.image_size, args.batch_size, args.workers, False
    )
    if args.smoke:
        args.epochs = 1

    model = build_model(num_colors=6, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.03
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch = 0
    best_face_acc = -1.0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_face_acc = float(checkpoint.get("best_face_acc", best_face_acc))
        print(f"resumed from {args.resume} at epoch {start_epoch}", flush=True)

    config = {
        **vars(args),
        "device": str(device),
        "parameters": model.num_parameters(),
        "class_order": "URFDLB",
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "test_images": len(test_loader.dataset),
    }
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)
    print(f"model parameters: {model.num_parameters():,}", flush=True)

    log_path = log_dir / "train.csv"
    if not log_path.exists() or start_epoch == 0:
        with open(log_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_cell_acc",
                    "train_face_acc",
                    "val_loss",
                    "val_cell_acc",
                    "val_face_acc",
                    "lr",
                    "epoch_seconds",
                ]
            )

    epochs_without_improvement = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = time.time()
        loss_sum = 0.0
        cell_correct = 0
        face_correct = 0
        seen = 0
        for step, (images, targets, _) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits.reshape(-1, 6), targets.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            batch = targets.shape[0]
            loss_sum += loss.item() * batch
            predictions = logits.detach().argmax(dim=-1)
            cell_correct += (predictions == targets).sum().item()
            face_correct += (predictions == targets).all(dim=1).sum().item()
            seen += batch
            if step % 50 == 0:
                print(
                    f"epoch={epoch + 1}/{args.epochs} step={step}/{len(train_loader)} "
                    f"loss={loss_sum / seen:.4f} cell={cell_correct / (seen * 9):.4f} "
                    f"face={face_correct / seen:.4f}",
                    flush=True,
                )
            if args.smoke and step >= 8:
                break

        # Refresh statistics on the portion seen (smoke runs use only eight steps).
        train_metrics = {
            "loss": loss_sum / max(seen, 1),
            "cell_acc": cell_correct / max(seen * 9, 1),
            "face_acc": face_correct / max(seen, 1),
        }
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - started
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch={epoch + 1} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_cell={val_metrics['cell_acc']:.4f} val_face={val_metrics['face_acc']:.4f} "
            f"time={elapsed:.1f}s",
            flush=True,
        )
        with open(log_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    epoch + 1,
                    train_metrics["loss"],
                    train_metrics["cell_acc"],
                    train_metrics["face_acc"],
                    val_metrics["loss"],
                    val_metrics["cell_acc"],
                    val_metrics["face_acc"],
                    lr,
                    elapsed,
                ]
            )

        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "best_face_acc": max(best_face_acc, val_metrics["face_acc"]),
            "config": config,
        }
        torch.save(checkpoint, out_dir / "checker_lattice_last.pt")
        if val_metrics["face_acc"] > best_face_acc:
            best_face_acc = val_metrics["face_acc"]
            epochs_without_improvement = 0
            torch.save(checkpoint, out_dir / "checker_lattice_best.pt")
            print(f"saved new best: face_acc={best_face_acc:.4f}", flush=True)
        else:
            epochs_without_improvement += 1
        scheduler.step()

        if args.smoke:
            break
        if epochs_without_improvement >= args.patience:
            print("early stopping", flush=True)
            break

    best_checkpoint = torch.load(
        out_dir / "checker_lattice_best.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best_checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    result = {
        "parameters": model.num_parameters(),
        "best_val_face_acc": best_checkpoint.get("best_face_acc"),
        "test": test_metrics,
    }
    (log_dir / "test_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("TEST", json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
