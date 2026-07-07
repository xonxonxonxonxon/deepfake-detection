"""
Fine-tune facebook/convnext-tiny-224 on real/fake face data for ensemble detection.

This produces a second model with a fundamentally different architecture (CNN)
from the primary SigLIP2 model (ViT). When used together in detector.py, the
two models' predictions are averaged — different inductive biases catch
different types of deepfakes.

Usage:
  python finetune_convnext.py

Then in detector.py:
    MODEL_IDS = ["./deepfake-finetuned", "./deepfake-convnext"]

Requires:
  pip install torch torchvision transformers accelerate
"""

import os
import sys
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter
import random
import io

# --- Config ---
TRAIN_DIR = "data/train"
VAL_DIR   = "data/val"
MODEL_ID  = "facebook/convnext-tiny-224"
OUTPUT_DIR = "./deepfake-convnext"
BATCH_SIZE = 32           # ConvNeXt-tiny is smaller than SigLIP, larger batch fits
EPOCHS     = 30
LEARNING_RATE = 5e-5
EARLY_STOP_PATIENCE = 6
WEIGHT_DECAY = 0.01
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# Label mapping (matches detector.py expectations)
LABEL2ID = {"real": 0, "fake": 1}
ID2LABEL = {0: "Real", 1: "Fake"}


# ============================================================
# Data Augmentation (same as SigLIP training)
# ============================================================
def _jpeg_compress(img: Image.Image) -> Image.Image:
    quality = random.randint(50, 90)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

train_augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10, fill=128),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), fill=128),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
    transforms.RandomApply([transforms.Lambda(_jpeg_compress)], p=0.2),
])


# ============================================================
# Dataset (uses the processor's resize/normalize internally,
# but we apply augmentation BEFORE that)
# ============================================================
class FaceDataset(Dataset):
    def __init__(self, root_dir, processor, augment=False):
        self.samples = []
        self.processor = processor
        self.augment = augment
        for label, class_name in enumerate(["real", "fake"]):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".avif")):
                    self.samples.append((os.path.join(class_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.augment:
            img = train_augmentation(img)

        inputs = self.processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), label


# ============================================================
# Training
# ============================================================
def main():
    print(f"Using device: {DEVICE}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Base model: {MODEL_ID}")

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    print(f"\nLoading base model {MODEL_ID} ...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)

    # Replace classifier head: 1000 → 2 (Real/Fake)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, 2)
    print(f"Replaced classifier: {in_features} -> 2 (Real/Fake)")

    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID
    model.to(DEVICE)
    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.2f}%)")

    # --- Datasets ---
    train_dataset = FaceDataset(TRAIN_DIR, processor, augment=True)
    val_dataset = FaceDataset(VAL_DIR, processor, augment=False)
    print(f"Training samples: {len(train_dataset)} (with augmentation)")
    print(f"Validation samples: {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("ERROR: No training samples found!")
        return
    if len(val_dataset) == 0:
        print("ERROR: No validation samples found!")
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)

    # Cosine annealing with linear warmup
    warmup_epochs = 3
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = len(train_loader) * warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler() if DEVICE == "cuda" else None

    # Compute class weights from training data (inverse frequency)
    real_count = len([s for s in train_dataset.samples if s[1] == 0])
    fake_count = len([s for s in train_dataset.samples if s[1] == 1])
    total = real_count + fake_count
    w_real = total / (2.0 * real_count)
    w_fake = total / (2.0 * fake_count)
    class_weights = torch.tensor([w_real, w_fake], dtype=torch.float, device=DEVICE)
    print(f"Class weights: Real={w_real:.3f}, Fake={w_fake:.3f}")

    # --- Training loop ---
    best_val_acc = 0
    epochs_no_improve = 0

    print(f"\n{'='*60}")
    print(f"Starting training for {EPOCHS} epochs...")
    print(f"{'='*60}\n")

    for epoch in range(EPOCHS):
        # --- Train ---
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()

            if scaler:
                with torch.amp.autocast(device_type="cuda"):
                    outputs = model(pixel_values=pixel_values, labels=labels)
                    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
                    loss = loss_fn(outputs.logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss_fn = nn.CrossEntropyLoss(weight=class_weights)
                loss = loss_fn(outputs.logits, labels)
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            preds = outputs.logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            scheduler.step()

        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total * 100

        # --- Validate ---
        model.eval()
        correct = 0
        total_val = 0
        val_loss = 0
        with torch.no_grad():
            for pixel_values, labels in val_loader:
                pixel_values = pixel_values.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                outputs = model(pixel_values=pixel_values, labels=labels)
                val_loss += outputs.loss.item()
                preds = outputs.logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total_val += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total_val * 100

        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch + 1:2d}  "
              f"LR: {current_lr:.2e}  "
              f"Train Loss: {avg_train_loss:.4f} ({train_acc:.1f}%)  "
              f"Val Loss: {avg_val_loss:.4f} ({val_acc:.1f}%)")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0

            os.makedirs(OUTPUT_DIR, exist_ok=True)
            model.save_pretrained(OUTPUT_DIR)
            processor.save_pretrained(OUTPUT_DIR)

            with open(os.path.join(OUTPUT_DIR, ".best_acc"), "w") as f:
                f.write(f"{best_val_acc:.4f}")

            print(f"  -> *** New best! Saved to {OUTPUT_DIR} **")
        else:
            epochs_no_improve += 1
            print(f"  -> No improvement ({epochs_no_improve}/{EARLY_STOP_PATIENCE})")

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping — no improvement for {EARLY_STOP_PATIENCE} epochs")
            break

    print(f"\n{'='*60}")
    print(f"=== Training Complete! ===")
    print(f"Best validation accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {OUTPUT_DIR}")
    print(f"Add to detector.py MODEL_IDS: [\"{OUTPUT_DIR}\", \"./deepfake-finetuned\"]")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
