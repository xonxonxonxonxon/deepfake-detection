"""
Fine-tune king1oo1/deepfake-model with data augmentation for better accuracy.
Uses manual LoRA (no PEFT) to avoid PEFT + SigLIP compatibility issues.

Improvements over v1:
  - Data augmentation (flip, rotate, color jitter, sharpen)
  - Higher LoRA rank (r=16)
  - Cosine annealing LR scheduler with warmup
  - More epochs (25) with early stopping (patience 5)
  - Lower learning rate (1e-4)
  - Resume support: pass --resume to continue training from ./deepfake-finetuned/
  - Checkpoint saving at each best epoch

Usage:
  python finetune.py              # Train from scratch
  python finetune.py --resume     # Continue training from existing model
  python finetune.py --resume --epochs 10  # Resume for 10 more epochs

Then in detector.py:
    MODEL_IDS = ["./deepfake-finetuned"]
"""

import os
import copy
import io
import math
import random
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter

# --- Config ---
TRAIN_DIR = "data/train"
VAL_DIR   = "data/val"
MODEL_ID  = "king1oo1/deepfake-model"
OUTPUT_DIR = "./deepfake-finetuned"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
BATCH_SIZE = 16
EPOCHS     = 25            # default; overridden if --epochs passed
LEARNING_RATE = 1e-4
LORA_R    = 32             # increased from 16 for more capacity
LORA_ALPHA = 64            # scaling = alpha / r = 2
EARLY_STOP_PATIENCE = 6    # increased slightly for resume runs
WEIGHT_DECAY = 0.01
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# Class weights for imbalanced data
# Counts: ~600 real (class 0), ~400-600 fake (class 1) — compute dynamically
USE_CLASS_WEIGHTS = True


# ============================================================
# Manual LoRA Layer
# ============================================================
class LoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        self.weight = nn.Parameter(original_linear.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(original_linear.bias.data.clone(), requires_grad=False) if original_linear.bias is not None else None

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.lora_A = nn.Linear(self.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return (F.linear(x, self.weight, self.bias)
                + self.scaling * self.lora_B(self.lora_A(x)))

    def merge_and_replace(self):
        merged_weight = self.weight + self.scaling * (self.lora_B.weight @ self.lora_A.weight)
        new_linear = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        new_linear.weight.data = merged_weight
        if self.bias is not None:
            new_linear.bias.data = self.bias
        return new_linear


# ============================================================
# Utilities
# ============================================================
def add_lora_to_model(module, target_names, r=8, alpha=16):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in target_names:
            wrapped = LoRALinear(child, r=r, alpha=alpha)
            setattr(module, name, wrapped)
        else:
            add_lora_to_model(child, target_names, r, alpha)
    return module


def merge_lora_and_restore(module):
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merge_and_replace())
        else:
            merge_lora_and_restore(child)
    return module


def count_trainable(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ============================================================
# Data Augmentation
# ============================================================
# These transforms are applied BEFORE the processor's resize+normalize
# They operate on PIL Images and are designed for face photos
def _jpeg_compress(img: Image.Image) -> Image.Image:
    """Simulate JPEG compression artifacts (common in deepfakes)."""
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
# Dataset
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

        # Apply augmentation for training set only
        if self.augment:
            img = train_augmentation(img)

        inputs = self.processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), label


# ============================================================
# Parse CLI args
# ============================================================
def parse_args():
    resume = "--resume" in sys.argv
    epochs = EPOCHS
    for i, arg in enumerate(sys.argv):
        if arg == "--epochs" and i + 1 < len(sys.argv):
            try:
                epochs = int(sys.argv[i + 1])
            except ValueError:
                pass
    return resume, epochs


# ============================================================
# Main
# ============================================================
def main():
    resume, num_epochs = parse_args()

    print(f"Using device: {DEVICE}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Epochs: {num_epochs}")
    if resume:
        print("Mode: RESUME (continuing from existing model)")
    else:
        print("Mode: TRAIN FROM SCRATCH")

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    if resume and os.path.isdir(OUTPUT_DIR) and os.path.exists(os.path.join(OUTPUT_DIR, "model.safetensors")):
        print(f"\nLoading existing model from {OUTPUT_DIR} ...")
        processor = AutoImageProcessor.from_pretrained(OUTPUT_DIR)
        model = AutoModelForImageClassification.from_pretrained(OUTPUT_DIR)
        starting_epoch = 0  # we track best separately, don't need exact epoch
        print("Loaded merged model from previous training run.")
    else:
        if resume:
            print(f"WARNING: --resume specified but {OUTPUT_DIR} not found. Starting from scratch.")
        print(f"\nLoading base model {MODEL_ID} ...")
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
        starting_epoch = 0

    print(f"Classes: {model.config.id2label}")

    # --- Add LoRA adapters (attention + MLP layers) ---
    model = add_lora_to_model(model, ["q_proj", "v_proj", "k_proj", "out_proj",
                                       "fc1", "fc2"],
                               r=LORA_R, alpha=LORA_ALPHA)
    model.to(DEVICE)
    model.train()

    trainable, total = count_trainable(model)
    print(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.2f}%)")

    # --- Datasets (augmentation on train only) ---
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
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Cosine annealing with linear warmup
    warmup_epochs = 3
    total_steps = len(train_loader) * num_epochs
    warmup_steps = len(train_loader) * warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        # Cosine decay from 1.0 to 0.0 after warmup
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # --- Load best checkpoint if resuming ---
    best_val_acc = 0
    epochs_no_improve = 0

    # Check for previous best checkpoint to resume from
    best_model_path = os.path.join(OUTPUT_DIR, "model.safetensors")
    if resume and os.path.exists(best_model_path):
        # We already loaded the best merged model above;
        # now try to read a .best_acc file to know the previous best
        acc_file = os.path.join(OUTPUT_DIR, ".best_acc")
        if os.path.exists(acc_file):
            with open(acc_file) as f:
                try:
                    best_val_acc = float(f.read().strip())
                    print(f"Previous best validation accuracy: {best_val_acc:.1f}%")
                except ValueError:
                    pass

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    scaler = torch.amp.GradScaler() if DEVICE == "cuda" else None

    # Compute class weights from training data (inverse frequency)
    if USE_CLASS_WEIGHTS:
        real_count = len([s for s in train_dataset.samples if s[1] == 0])
        fake_count = len([s for s in train_dataset.samples if s[1] == 1])
        total = real_count + fake_count
        # Weight = total / (num_classes * class_count)  — balanced weighting
        w_real = total / (2.0 * real_count)
        w_fake = total / (2.0 * fake_count)
        class_weights = torch.tensor([w_real, w_fake], dtype=torch.float, device=DEVICE)
        print(f"Class weights (inverse frequency): Real={w_real:.3f}, Fake={w_fake:.3f}")
    else:
        class_weights = None

    print(f"\n{'='*60}")
    print(f"Starting training for {num_epochs} epochs...")
    print(f"{'='*60}\n")

    for epoch in range(num_epochs):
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
                    if USE_CLASS_WEIGHTS:
                        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
                        loss = loss_fn(outputs.logits, labels)
                    else:
                        loss = outputs.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(pixel_values=pixel_values, labels=labels)
                if USE_CLASS_WEIGHTS:
                    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
                    loss = loss_fn(outputs.logits, labels)
                else:
                    loss = outputs.loss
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
        print(f"Epoch {starting_epoch + epoch + 1:2d}  "
              f"LR: {current_lr:.2e}  "
              f"Train Loss: {avg_train_loss:.4f} ({train_acc:.1f}%)  "
              f"Val Loss: {avg_val_loss:.4f} ({val_acc:.1f}%)")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0

            # Save merged model (what detector.py loads)
            merged_model = copy.deepcopy(model)
            merged_model = merge_lora_and_restore(merged_model)
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            merged_model.save_pretrained(OUTPUT_DIR)
            processor.save_pretrained(OUTPUT_DIR)

            # Save best accuracy tracker
            with open(os.path.join(OUTPUT_DIR, ".best_acc"), "w") as f:
                f.write(f"{best_val_acc:.4f}")

            print(f"  -> *** New best! Saved to {OUTPUT_DIR} **")
        else:
            epochs_no_improve += 1
            print(f"  -> No improvement ({epochs_no_improve}/{EARLY_STOP_PATIENCE})")

        # Early stopping
        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping triggered — no improvement for {EARLY_STOP_PATIENCE} epochs")
            break

    print(f"\n{'='*60}")
    print(f"=== Training Complete! ===")
    print(f"Best validation accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
