"""
SpineFlow - CNN Training Script
--------------------------------
Trains a ResNet34 (transfer learning) to classify spinal X-rays into
pathology categories, exactly as described in your proposal (SO1).

HOW TO USE
1. Download a dataset (recommended: Kaggle "the-vertebrae-xray-images"
   by yasserhessein, or any X-ray dataset organized the same way).
2. Arrange your data like this (ImageFolder format - one folder per class):

   data/
     train/
       Healthy/
         img1.png
         img2.png
       Spondylolisthesis/
         img3.png
       Scoliosis/
         img4.png
     val/
       Healthy/
       Spondylolisthesis/
       Scoliosis/

   (If you only have ONE folder of images per class, run
   `split_dataset()` below first to auto-create train/val for you.)

3. Install requirements:
   pip install torch torchvision pillow scikit-learn matplotlib

4. Run:
   python train_spine_cnn.py --data_dir ./data --epochs 15

This will save the trained model to spine_model.pth and print
accuracy/precision per class (what your proposal calls for in SO1).
"""

import argparse
import copy
import os
import random
import shutil
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix


def split_dataset(source_dir, dest_dir, val_ratio=0.2, seed=42):
    """
    Use this ONLY if your dataset is a single folder per class with no
    train/val split yet, e.g.:
        source_dir/Healthy/*.png
        source_dir/Spondylolisthesis/*.png
    This will create dest_dir/train/... and dest_dir/val/... for you.
    """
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

    print(f"\nDone. New dataset ready at: {dest_dir}")


def get_dataloaders(data_dir, batch_size=16, img_size=224):
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # X-rays are grayscale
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


def build_model(num_classes, freeze_backbone=True):
    """ResNet34 pretrained on ImageNet, fine-tuned on spine X-rays (SO1)."""
    model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final layer for our number of classes
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, num_classes)
    )
    return model


def train(model, train_loader, val_loader, classes, epochs, device, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        start = time.time()
        model.train()
        running_loss, running_correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = val_correct / val_total
        scheduler.step()
        elapsed = time.time() - start

        print(f"Epoch {epoch+1}/{epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
              f"val_acc={val_acc:.3f} | {elapsed:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    print(f"\nBest validation accuracy: {best_acc:.3f}")
    print("\nFinal classification report (matches SO1's accuracy/precision requirement):")
    print(classification_report(all_labels, all_preds, target_names=classes, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(all_labels, all_preds))

    return model, best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data",
                         help="Path to data/ folder containing train/ and val/")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default="spine_model.pth")
    parser.add_argument("--split_source", type=str, default=None,
                         help="If set, auto-split a single-folder dataset "
                              "at this path into train/val before training")
    args = parser.parse_args()

    if args.split_source:
        split_dataset(args.split_source, args.data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, classes = get_dataloaders(
        args.data_dir, batch_size=args.batch_size)
    print(f"Classes found: {classes}")

    model = build_model(num_classes=len(classes)).to(device)
    model, best_acc = train(model, train_loader, val_loader, classes,
                             args.epochs, device, args.lr)

    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "val_accuracy": best_acc,
    }, args.output)
    print(f"\nModel saved to {args.output}")


if __name__ == "__main__":
    main()
