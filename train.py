"""
Fine-tune ResNet-18 on SCUT-FBP5500 + MEBeauty for facial attractiveness prediction.
Loads existing pretrained weights and continues training on the combined dataset.
All scores normalized to 1-10 range.

Usage:
  python train.py                    # fine-tune from existing weights
  python train.py --from-scratch     # train from ImageNet weights
"""

import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split


class FaceDataset(Dataset):
    def __init__(self, image_paths, scores, transform=None):
        self.image_paths = image_paths
        self.scores = scores
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        score = torch.tensor(self.scores[idx], dtype=torch.float32)
        return img, score


def load_scut(dataset_dir="dataset"):
    """Load SCUT-FBP5500 — scores already 1-5."""
    labels_path = os.path.join(dataset_dir, "labels.txt")
    images_dir = os.path.join(dataset_dir, "Images", "Images")

    paths, scores = [], []
    with open(labels_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                fname, score = parts[0], float(parts[1])
                img_path = os.path.join(images_dir, fname)
                if os.path.exists(img_path):
                    paths.append(img_path)
                    scores.append(score)

    print(f"  SCUT: {len(paths)} images (1-5)")
    return paths, scores


def load_mebeauty(dataset_dir="dataset/MEBeauty"):
    """Load MEBeauty — scores 1-10, scaled down to 1-5."""
    images_base = os.path.join(dataset_dir, "original_images")
    paths, scores = [], []

    for split_file in ["train_universal_scores.csv", "test_universal_scores.csv"]:
        score_path = os.path.join(dataset_dir, "scores", split_file)
        if not os.path.exists(score_path):
            continue
        with open(score_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_path = row["image"].replace("images/", "")
                img_path = os.path.join(images_base, rel_path)
                if os.path.exists(img_path):
                    paths.append(img_path)
                    # Scale 1-10 → 1-5
                    raw = float(row["score"])
                    scores.append((raw - 1) * (4 / 9) + 1)

    print(f"  MEBeauty: {len(paths)} images (scaled to 1-5)")
    return paths, scores


def build_model():
    """ResNet-18 with single output for regression."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, 1)
    return model


def main():
    from_scratch = "--from-scratch" in sys.argv

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Load both datasets
    print("\nLoading datasets...")
    scut_paths, scut_scores = load_scut()
    me_paths, me_scores = load_mebeauty()

    all_paths = scut_paths + me_paths
    all_scores = scut_scores + me_scores
    print(f"  Combined: {len(all_paths)} images")
    print(f"  Score range: {min(all_scores):.2f} - {max(all_scores):.2f}")
    print(f"  Mean score: {np.mean(all_scores):.2f}")

    # Train/val split (stratified-ish by binning scores)
    train_paths, val_paths, train_scores, val_scores = train_test_split(
        all_paths, all_scores, test_size=0.15, random_state=42
    )
    print(f"  Train: {len(train_paths)}, Val: {len(val_paths)}")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = FaceDataset(train_paths, train_scores, train_transform)
    val_ds = FaceDataset(val_paths, val_scores, val_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    # Model
    model = build_model()

    if not from_scratch and os.path.exists("beauty_model.pth"):
        print("\nLoading existing weights from beauty_model.pth...")
        state = torch.load("beauty_model.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        print("  Loaded all weights (1-5 scale)")
    else:
        print("\nTraining from ImageNet weights")

    model = model.to(device)
    criterion = nn.MSELoss()

    # Phase 1: Fine-tune fc only (3 epochs)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)

    print("\n--- Phase 1: Training head (3 epochs) ---")
    for epoch in range(3):
        model.train()
        train_loss = 0
        for imgs, scores_batch in train_loader:
            imgs, scores_batch = imgs.to(device), scores_batch.to(device)
            preds = model(imgs).squeeze()
            loss = criterion(preds, scores_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for imgs, scores_batch in val_loader:
                preds = model(imgs.to(device)).squeeze()
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(scores_batch.numpy())

        mae = np.mean(np.abs(np.array(val_preds) - np.array(val_true)))
        corr = np.corrcoef(val_preds, val_true)[0, 1]
        print(f"  Epoch {epoch+1}/3 | Loss: {train_loss/len(train_loader):.4f} | MAE: {mae:.3f} | Pearson: {corr:.4f}")

    # Phase 2: Fine-tune everything (15 epochs)
    for param in model.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    print("\n--- Phase 2: Fine-tuning all layers (15 epochs) ---")
    best_corr = 0
    for epoch in range(15):
        model.train()
        train_loss = 0
        for imgs, scores_batch in train_loader:
            imgs, scores_batch = imgs.to(device), scores_batch.to(device)
            preds = model(imgs).squeeze()
            loss = criterion(preds, scores_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for imgs, scores_batch in val_loader:
                preds = model(imgs.to(device)).squeeze()
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(scores_batch.numpy())

        val_preds = np.array(val_preds)
        val_true = np.array(val_true)
        mae = np.mean(np.abs(val_preds - val_true))
        corr = np.corrcoef(val_preds, val_true)[0, 1]

        print(f"  Epoch {epoch+1}/15 | Loss: {train_loss/len(train_loader):.4f} | MAE: {mae:.3f} | Pearson: {corr:.4f}")

        if corr > best_corr:
            best_corr = corr
            torch.save(model.state_dict(), "beauty_model_v2.pth")
            print(f"    -> Saved best model (Pearson: {corr:.4f})")

    print(f"\nDone! Best Pearson: {best_corr:.4f}")
    print("Model saved to: beauty_model_v2.pth")
    print("\nTo export for web:")
    print("  python -c \"import torch; from torchvision import models; import torch.nn as nn; m=models.resnet18(weights=None); m.fc=nn.Linear(512,1); m.load_state_dict(torch.load('beauty_model_v2.pth',map_location='cpu')); m.eval(); torch.onnx.export(m,torch.randn(1,3,224,224),'web/beauty_model.onnx',input_names=['input'],output_names=['score'],opset_version=13,dynamo=False)\"")


if __name__ == "__main__":
    main()
