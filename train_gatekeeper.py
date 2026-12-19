"""
SpineFlow - Gatekeeper model (binary: "Spine" vs "Other")
----------------------------------------------------------
The 3-class diagnosis model must always answer Normal / Scoliosis /
Spondylolisthesis, even for a chest X-ray, because softmax distributes 100%
probability over the classes it knows. The gatekeeper runs first and rejects
images that do not look like a spine X-ray.

This file provides the model definition (used by utils.py), the data
helpers, and a simple phase-1 training CLI. For the full two-phase procedure
used for the final model, see train_two_phase.py.

Expected data layout (ImageFolder; class folders are sorted alphabetically,
so the class order is ['Other', 'Spine']):

    gatekeeper_data/
      Spine/   <- all spine X-rays (Normal + Scoliosis + Spondylolisthesis)
      Other/   <- X-rays of other body parts (chest, hand, skull, knee, pelvis, ...)

Usage:
    python train_gatekeeper.py --split_source ./gatekeeper_raw \
        --data_dir ./gatekeeper_split --epochs 10
"""

import argparse
import copy
import os
import random
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix


def split_dataset(source_dir, dest_dir, val_ratio=0.2, seed=42):
    """Split a folder-per-class dataset into dest_dir/train and dest_dir/val."""
    random.seed(seed)
    classes = [d for d in os.listdir(source_dir)
               if os.path.isdir(os.path.join(source_dir, d))]

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(cls_path)
                  if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        random.shuffle(images)

        n_val = max(1, int(len(images) * val_ratio))
        val_imgs = images[:n_val]
        train_imgs = images[n_val:]

        for split_name, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
            out_dir = os.path.join(dest_dir, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            for img in split_imgs:
                shutil.copy(os.path.join(cls_path, img), os.path.join(out_dir, img))

        print(f"[{cls}] train={len(train_imgs)} val={len(val_imgs)}")


def get_dataloaders(data_dir, batch_size=16, img_size=224):
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(0.2),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, train_ds.classes


def build_gatekeeper_model(freeze_backbone=True):
    """ResNet18 (ImageNet weights) with a new 2-class head: Other / Spine."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, 2),
    )
    return model


def train(model, train_loader, val_loader, classes, epochs, device, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        running_correct, total = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        val_correct, val_total = 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = val_correct / val_total
        scheduler.step()
        print(f"Epoch {epoch+1}/{epochs} | train_acc={running_correct/total:.3f} | val_acc={val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    print(f"\nBest validation accuracy: {best_acc:.3f}")
    print(classification_report(all_labels, all_preds, target_names=classes, zero_division=0))
    print(confusion_matrix(all_labels, all_preds))
    return model, best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./gatekeeper_split")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output", type=str, default="gatekeeper_model.pth")
    parser.add_argument("--split_source", type=str, default=None,
                        help="If set, split this folder-per-class dataset into --data_dir first")
    args = parser.parse_args()

    if args.split_source:
        split_dataset(args.split_source, args.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, classes = get_dataloaders(args.data_dir, batch_size=args.batch_size)
    print(f"Classes found: {classes}")  # expected: ['Other', 'Spine']

    model = build_gatekeeper_model().to(device)
    model, best_acc = train(model, train_loader, val_loader, classes, args.epochs, device)

    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "val_accuracy": best_acc,
    }, args.output)
    print(f"\nGatekeeper model saved to {args.output}")


if __name__ == "__main__":
    main()
