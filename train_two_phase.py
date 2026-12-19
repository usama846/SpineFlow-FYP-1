"""
SpineFlow - Two-phase training with class-weighted loss
--------------------------------------------------------
This is the training procedure used for the final models
(diagnosis model v5 and gatekeeper v4). It was originally run
as notebook cells on Kaggle; this script packages it.

Phase 1: backbone frozen, only the new classification head is trained.
Phase 2: layer3 + layer4 are unfrozen and fine-tuned at a much lower
         learning rate, so the network adapts to X-ray textures.

Class weights: pass --real_counts with the number of REAL (pre-augmentation)
images per class. Classes with fewer real images get a larger loss weight.

IMPORTANT (avoids data leakage): split the real images into train/val FIRST,
augment ONLY the training split, and keep validation images untouched.

Examples
--------
Diagnosis model (ResNet34, 3 classes):
    python train_two_phase.py --model diagnosis --data_dir ./data \
        --real_counts Normal:63,Scol:154,Spond:64 \
        --phase1_epochs 15 --phase2_epochs 15 --output spine_model_v5.pth

Gatekeeper (ResNet18, Spine vs Other):
    python train_two_phase.py --model gatekeeper --data_dir ./gatekeeper_split \
        --real_counts Other:25,Spine:363 \
        --phase1_epochs 10 --phase2_epochs 10 --output gatekeeper_model_v4.pth

The saved checkpoint contains: model_state_dict, classes, val_accuracy
(exactly what utils.py expects).
"""

import argparse
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix

from train_spine_cnn import get_dataloaders, build_model
from train_gatekeeper import build_gatekeeper_model


def parse_counts(text):
    """'Normal:63,Scol:154' -> {'Normal': 63, 'Scol': 154}"""
    counts = {}
    for item in text.split(","):
        name, value = item.split(":")
        counts[name.strip()] = int(value)
    return counts


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    preds_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
    return correct / total, preds_all, labels_all


def run_phase(name, model, optimizer, scheduler, epochs, train_loader,
              val_loader, criterion, device, best):
    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        val_acc, _, _ = evaluate(model, val_loader, device)
        scheduler.step()
        print(f"{name} epoch {epoch+1}/{epochs} | train_acc={correct/total:.3f} | val_acc={val_acc:.3f}")

        if val_acc > best["acc"]:
            best["acc"] = val_acc
            best["weights"] = copy.deepcopy(model.state_dict())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["diagnosis", "gatekeeper"], required=True)
    parser.add_argument("--data_dir", required=True, help="folder containing train/ and val/")
    parser.add_argument("--real_counts", default=None,
                        help="real image count per class, e.g. Normal:63,Scol:154,Spond:64")
    parser.add_argument("--phase1_epochs", type=int, default=15)
    parser.add_argument("--phase2_epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, classes = get_dataloaders(args.data_dir, batch_size=args.batch_size)
    print("Classes found:", classes)

    if args.real_counts:
        counts = parse_counts(args.real_counts)
        missing = [c for c in classes if c not in counts]
        if missing:
            raise SystemExit(f"--real_counts is missing classes: {missing} (found: {classes})")
        total_real = sum(counts[c] for c in classes)
        weights = torch.tensor([total_real / counts[c] for c in classes],
                               dtype=torch.float32).to(device)
        print("Class weights:", dict(zip(classes, [round(w, 3) for w in weights.tolist()])))
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    if args.model == "diagnosis":
        model = build_model(num_classes=len(classes))
    else:
        model = build_gatekeeper_model()
    model = model.to(device)

    best = {"acc": 0.0, "weights": copy.deepcopy(model.state_dict())}

    # ---- Phase 1: head only ----
    optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
    run_phase("Phase1", model, optimizer, scheduler, args.phase1_epochs,
              train_loader, val_loader, criterion, device, best)
    model.load_state_dict(best["weights"])
    print(f"\nPhase 1 best val accuracy: {best['acc']:.3f}\n")

    # ---- Phase 2: unfreeze layer3, layer4 and fine-tune ----
    for name, param in model.named_parameters():
        if "layer3" in name or "layer4" in name or "fc" in name:
            param.requires_grad = True
    optimizer = optim.Adam([
        {"params": model.layer3.parameters(), "lr": 1e-5},
        {"params": model.layer4.parameters(), "lr": 1e-5},
        {"params": model.fc.parameters(), "lr": 1e-4},
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    run_phase("Phase2", model, optimizer, scheduler, args.phase2_epochs,
              train_loader, val_loader, criterion, device, best)

    # ---- Final evaluation with the exact weights that get saved ----
    model.load_state_dict(best["weights"])
    acc, preds, labels = evaluate(model, val_loader, device)
    print(f"\nFINAL best validation accuracy: {best['acc']:.3f}")
    print(classification_report(labels, preds, target_names=classes, zero_division=0))
    print(confusion_matrix(labels, preds))

    torch.save({"model_state_dict": model.state_dict(),
                "classes": classes,
                "val_accuracy": best["acc"]}, args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
