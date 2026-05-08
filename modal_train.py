"""
Train EfficientNet-B0 on SCUT-FBP5500 + MEBeauty on Modal A100.
v5 config: weighted MSE + oversampling, 0-10 stretched labels.
Runs 5 seeds in parallel, saves all models.

Usage:
  modal run modal_train.py
"""

import modal
import os
import time

app = modal.App("face-attractiveness-training")

data_volume = modal.Volume.from_name("face-training-data", create_if_missing=True)
results_volume = modal.Volume.from_name("face-training-results", create_if_missing=True)

DATA_DIR = "/data"
RESULTS_DIR = "/results"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch>=2.1.0",
        "torchvision",
        "opencv-python-headless",
        "pillow",
        "scikit-learn",
        "numpy",
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=1800,
    volumes={DATA_DIR: data_volume, RESULTS_DIR: results_volume},
)
def train(seed: int = 42):
    import csv
    import time as _time
    import shutil
    import math
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from torchvision import transforms, models
    from PIL import Image
    from sklearn.model_selection import train_test_split

    # Set seed everywhere
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Seed {seed} | Device: {device} ===")

    # --- Copy data to local SSD ---
    LOCAL = "/tmp/training_data"
    if not os.path.exists(LOCAL):
        print("Copying data to local SSD...")
        t0 = _time.time()
        shutil.copytree(DATA_DIR, LOCAL)
        print(f"  Done in {_time.time()-t0:.1f}s")

    # --- Load datasets ---
    scut_paths, scut_scores = [], []
    with open(os.path.join(LOCAL, "scut", "labels.txt")) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                img_path = os.path.join(LOCAL, "scut", "Images", "Images", parts[0])
                if os.path.exists(img_path):
                    scut_paths.append(img_path)
                    scut_scores.append(float(parts[1]))

    me_paths, me_scores = [], []
    me_base = os.path.join(LOCAL, "mebeauty", "original_images")
    for split_file in ["train_universal_scores.csv", "test_universal_scores.csv"]:
        score_path = os.path.join(LOCAL, "mebeauty", "scores", split_file)
        if not os.path.exists(score_path):
            continue
        with open(score_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(me_base, row["image"].replace("images/", ""))
                if os.path.exists(img_path):
                    me_paths.append(img_path)
                    me_scores.append((float(row["score"]) - 1) * (4 / 9) + 1)

    all_paths = scut_paths + me_paths
    all_scores_raw = scut_scores + me_scores
    print(f"  Data: {len(all_paths)} images")

    # Stretch to 0-10
    raw_min = min(all_scores_raw)
    raw_max = max(all_scores_raw)
    all_scores = [(s - raw_min) / (raw_max - raw_min) * 10.0 for s in all_scores_raw]

    # --- Stratified split (70/15/15) — same split across all seeds ---
    score_bins = np.clip(np.digitize(all_scores, bins=np.arange(0, 11, 1.0)) - 1, 0, 9)

    trainval_paths, test_paths, trainval_scores, test_scores, trainval_bins, _ = train_test_split(
        all_paths, all_scores, score_bins,
        test_size=0.15, random_state=42, stratify=score_bins  # always seed 42 for split
    )
    trainval_bins2 = np.clip(np.digitize(trainval_scores, bins=np.arange(0, 11, 1.0)) - 1, 0, 9)
    train_paths, val_paths, train_scores, val_scores = train_test_split(
        trainval_paths, trainval_scores,
        test_size=0.176, random_state=42, stratify=trainval_bins2
    )
    print(f"  Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")

    # --- Oversampling weights ---
    train_arr = np.array(train_scores)
    bin_edges = np.arange(0, 11, 1.0)
    bin_idx = np.clip(np.digitize(train_arr, bin_edges) - 1, 0, len(bin_edges) - 2)
    bin_counts = np.bincount(bin_idx, minlength=len(bin_edges) - 1).astype(float)
    bin_counts[bin_counts == 0] = 1
    bin_weights = 1.0 / bin_counts
    bin_weights /= bin_weights.sum()
    bin_weights *= len(bin_weights)
    sample_weights = torch.tensor([bin_weights[b] for b in bin_idx], dtype=torch.float64)

    # --- Dataset ---
    class FaceDataset(Dataset):
        def __init__(self, paths, scores, transform):
            self.paths, self.scores, self.transform = paths, scores, transform
        def __len__(self):
            return len(self.paths)
        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img), torch.tensor(self.scores[idx], dtype=torch.float32)

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomGrayscale(p=0.05),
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
    test_ds = FaceDataset(test_paths, test_scores, val_transform)

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # --- Model ---
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    model = model.to(device)

    # --- Weighted MSE (v5 config) ---
    score_mean = np.mean(all_scores)
    score_std = np.std(all_scores)

    def weighted_mse(preds, targets):
        dist = ((targets - score_mean) / score_std).abs()
        weights = 1.0 + dist * 2.0
        return (weights * (preds - targets) ** 2).mean()

    # --- Optimizer ---
    backbone_params = [p for n, p in model.named_parameters() if "classifier" not in n]
    head_params = [p for n, p in model.named_parameters() if "classifier" in n]

    BASE_LR = 3e-4
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": BASE_LR / 10},
        {"params": head_params, "lr": BASE_LR},
    ], weight_decay=1e-4)

    total_steps = 50 * len(train_loader)
    warmup_steps = 500

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def evaluate(loader):
        model.eval()
        preds_list, true_list = [], []
        with torch.no_grad():
            for imgs, sb in loader:
                preds = model(imgs.to(device)).squeeze()
                preds_list.extend(preds.cpu().numpy())
                true_list.extend(sb.numpy())
        p, t = np.array(preds_list), np.array(true_list)
        return np.mean(np.abs(p - t)), np.corrcoef(p, t)[0, 1], p

    # --- Train ---
    MAX_EPOCHS = 50
    PATIENCE = 7
    best_corr = 0
    no_improve = 0
    step = 0
    model_name = f"beauty_seed{seed}.pth"

    print(f"\n--- Training seed {seed} ---")

    for epoch in range(MAX_EPOCHS):
        t_epoch = _time.time()
        model.train()
        train_loss = 0

        for imgs, sb in train_loader:
            imgs, sb = imgs.to(device), sb.to(device)
            loss = weighted_mse(model(imgs).squeeze(), sb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            train_loss += loss.item()

        mae, corr, val_preds = evaluate(val_loader)
        elapsed = _time.time() - t_epoch

        print(f"  Epoch {epoch+1:2d} | {elapsed:4.1f}s | Loss: {train_loss/len(train_loader):.4f} | MAE: {mae:.3f} | Pearson: {corr:.4f} | Range: [{val_preds.min():.2f}, {val_preds.max():.2f}]")

        # Always save latest
        torch.save(model.state_dict(), os.path.join(RESULTS_DIR, model_name))

        if corr > best_corr:
            best_corr = corr
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"beauty_seed{seed}_best.pth"))
            print(f"           -> Best so far (Pearson: {corr:.4f})")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch+1}")
                break

    # --- Test eval ---
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, f"beauty_seed{seed}_best.pth"), map_location=device))
    test_mae, test_corr, test_preds = evaluate(test_loader)

    print(f"\n  Seed {seed} Results:")
    print(f"    Val Pearson:  {best_corr:.4f}")
    print(f"    Test Pearson: {test_corr:.4f}")
    print(f"    Test MAE:     {test_mae:.4f}")
    print(f"    Pred range:   [{test_preds.min():.2f}, {test_preds.max():.2f}]")
    print(f"    Pred std:     {test_preds.std():.3f}")

    results_volume.commit()
    return {"seed": seed, "val_pearson": best_corr, "test_pearson": test_corr, "test_mae": test_mae,
            "pred_min": float(test_preds.min()), "pred_max": float(test_preds.max())}


@app.local_entrypoint()
def main():
    vol = modal.Volume.from_name("face-training-data", create_if_missing=True)

    existing = set()
    for entry in vol.listdir("/"):
        existing.add(entry.path)

    if "scut" in existing and "mebeauty" in existing:
        print("Dataset already on volume.")
    else:
        print("Uploading dataset...")
        with vol.batch_upload() as batch:
            batch.put_directory("dataset/Images", "scut/Images")
            batch.put_file("dataset/labels.txt", "scut/labels.txt")
            batch.put_directory("dataset/MEBeauty/original_images", "mebeauty/original_images")
            batch.put_directory("dataset/MEBeauty/scores", "mebeauty/scores")
        print("Upload complete.")

    # Run 5 seeds in parallel
    seeds = [42, 123, 456, 789, 1337]
    print(f"\nLaunching 5 training runs (seeds: {seeds})...")
    t0 = time.time()

    results = []
    for result in train.map(seeds):
        results.append(result)
        print(f"  Seed {result['seed']}: Val={result['val_pearson']:.4f} Test={result['test_pearson']:.4f} Range=[{result['pred_min']:.2f}, {result['pred_max']:.2f}]")

    # Summary
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"All 5 runs complete in {elapsed:.0f}s\n")
    print(f"{'Seed':>6} | {'Val':>8} | {'Test':>8} | {'MAE':>6} | {'Range'}")
    print(f"{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*6}-+-{'-'*20}")
    for r in sorted(results, key=lambda x: -x['test_pearson']):
        print(f"{r['seed']:>6} | {r['val_pearson']:>8.4f} | {r['test_pearson']:>8.4f} | {r['test_mae']:>6.4f} | [{r['pred_min']:.2f}, {r['pred_max']:.2f}]")

    best = max(results, key=lambda x: x['test_pearson'])
    print(f"\nBest: seed {best['seed']} (Test Pearson: {best['test_pearson']:.4f})")
    print(f"\nDownload all:")
    for s in seeds:
        print(f"  modal volume get face-training-results beauty_seed{s}_best.pth")
