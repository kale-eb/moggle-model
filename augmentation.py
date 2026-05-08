"""
Augmentation pipeline for facial attractiveness training.
Handles lighting debiasing + background suppression.

Usage:
  from augmentation import get_train_transform, get_val_transform
"""

import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as T


def apply_radial_vignette(image):
    """Apply radial vignette to suppress background at edges.
    Input: numpy array (H, W, 3), uint8.
    """
    h, w = image.shape[:2]
    cx, cy = w // 2, int(h * 0.45)  # slightly above center (face position)

    # Create distance mask
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2)
    dist_norm = dist / max_dist

    # Smooth falloff: 0 at center, 1 at edges
    mask = np.clip((dist_norm - 0.5) / 0.5, 0, 1)
    mask = mask ** 1.5  # sharper falloff

    # Blend toward gray (128) at edges
    gray = np.full_like(image, 128)
    mask_3d = mask[:, :, np.newaxis]
    result = (image * (1 - mask_3d * 0.7) + gray * mask_3d * 0.7).astype(np.uint8)
    return result


class VignetteTransform:
    """Torchvision-compatible transform that applies vignette."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if np.random.random() < self.p:
            arr = np.array(img)
            arr = apply_radial_vignette(arr)
            return Image.fromarray(arr)
        return img


class RandomShadowHighlight:
    """Randomly darken or brighten patches to simulate shadows/highlights."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if np.random.random() < self.p:
            arr = np.array(img).astype(np.float32)
            h, w = arr.shape[:2]
            # Random elliptical region
            cx = np.random.randint(w // 4, 3 * w // 4)
            cy = np.random.randint(h // 4, 3 * h // 4)
            rx = np.random.randint(w // 6, w // 2)
            ry = np.random.randint(h // 6, h // 2)
            Y, X = np.ogrid[:h, :w]
            mask = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2
            mask = np.clip(1 - mask, 0, 1)
            # Subtle shadow only — darken a region slightly
            factor = np.random.uniform(0.6, 0.85)
            arr = arr * (1 - mask[:, :, None] * (1 - factor))
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            return Image.fromarray(arr)
        return img


def get_train_transform():
    """Training transform with aggressive lighting augmentation + vignette."""
    return T.Compose([
        T.Resize((256, 256)),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(),
        # Lighting variation — moderate
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.06),
        T.RandomAutocontrast(p=0.2),
        T.RandomGrayscale(p=0.05),
        # Synthetic shadows/highlights
        RandomShadowHighlight(p=0.4),
        # Vignette to suppress background
        VignetteTransform(p=0.5),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_val_transform():
    """Validation transform — clean, no augmentation."""
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


if __name__ == "__main__":
    # Quick visual test
    import os

    img = Image.open("dataset/Images/Images/AF1.jpg").convert("RGB")
    train_tf = get_train_transform()

    # Generate 8 augmented versions
    thumbs = [np.array(img.resize((224, 224)))]
    for _ in range(7):
        aug = train_tf(img)
        # Undo normalization for display
        arr = aug.numpy().transpose(1, 2, 0)
        arr = arr * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
        thumbs.append(arr)

    grid = np.hstack([cv2.resize(t, (150, 150)) for t in thumbs])
    cv2.imwrite("augmentation_preview.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print("Saved augmentation_preview.png")
