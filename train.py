# ================================================
#   TRAINING SCRIPT - train.py
#   Trains the deepfake detector on your dataset
# ================================================
#
#   HOW TO RUN:
#   python train.py
#
#   DATASET STRUCTURE EXPECTED:
#   dataset/
#     real/   ← real face images
#     fake/   ← deepfake images
#
# ================================================


import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
import timm

# ─────────────────────────────────────────────
# SETTINGS — Change these as needed
# ─────────────────────────────────────────────

DATASET_DIR  = "dataset"          # Folder with real/ and fake/ subfolders
MODEL_SAVE   = "models/model.pth" # Where to save trained model
EPOCHS       = 10                 # Number of training rounds
BATCH_SIZE   = 16                 # Images per batch (reduce to 8 if RAM issues)
LEARNING_RATE = 0.0001            # How fast the model learns
IMAGE_SIZE   = 224                # Image size for model input
VAL_SPLIT    = 0.2                # 20% of data used for validation

# ─────────────────────────────────────────────
# STEP 1: PREPARE DATASET
# ─────────────────────────────────────────────

def prepare_data():
    print("\n📂 Loading dataset...")

    # Image transforms for training (with augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),           # Randomly flip images
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Slight color changes
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Image transforms for validation (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Load full dataset
    full_dataset = ImageFolder(root=DATASET_DIR, transform=train_transform)

    # Print class info
    print(f"   Classes found : {full_dataset.classes}")
    print(f"   Total images  : {len(full_dataset)}")

    # Split into train and validation
    val_size   = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Apply val transform to validation set
    val_dataset.dataset.transform = val_transform

    print(f"   Train images  : {train_size}")
    print(f"   Val images    : {val_size}")

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, full_dataset.classes


# ─────────────────────────────────────────────
# STEP 2: MODEL
# ─────────────────────────────────────────────

class DeepfakeDetector(nn.Module):
    def __init__(self):
        super(DeepfakeDetector, self).__init__()

        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        num_features = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


# ─────────────────────────────────────────────
# STEP 3: TRAINING LOOP
# ─────────────────────────────────────────────

def train():
    # Prepare data
    train_loader, val_loader, classes = prepare_data()

    # Figure out which label is "fake"
    # ImageFolder sorts alphabetically: fake=0, real=1
    fake_label = classes.index("fake") if "fake" in classes else 0
    print(f"\n   Fake label index: {fake_label} (classes: {classes})")

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n💻 Using: {device.upper()}")

    # Load model
    model = DeepfakeDetector().to(device)

    # Loss function and optimizer
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Learning rate scheduler (reduces LR every 3 epochs)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # Create models folder if it doesn't exist
    os.makedirs("models", exist_ok=True)

    best_val_acc = 0.0

    print(f"\n🚀 Starting Training for {EPOCHS} epochs...\n")
    print("="*65)

    for epoch in range(EPOCHS):

        # ── TRAINING PHASE ──
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)

            # Convert labels: fake=1, real=0
            # ImageFolder gives: fake=0, real=1 (alphabetical)
            # We flip it so fake=1
            binary_labels = (labels == fake_label).float().unsqueeze(1).to(device)

            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, binary_labels)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track stats
            train_loss += loss.item()
            predictions = (outputs >= 0.5).float()
            train_correct += (predictions == binary_labels).sum().item()
            train_total += binary_labels.size(0)

            # Print progress every 10 batches
            if (batch_idx + 1) % 10 == 0:
                print(f"   Epoch {epoch+1}/{EPOCHS} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        train_acc = train_correct / train_total * 100

        # ── VALIDATION PHASE ──
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                binary_labels = (labels == fake_label).float().unsqueeze(1).to(device)
                outputs = model(images)
                loss = criterion(outputs, binary_labels)
                val_loss += loss.item()
                predictions = (outputs >= 0.5).float()
                val_correct += (predictions == binary_labels).sum().item()
                val_total += binary_labels.size(0)

        val_acc = val_correct / val_total * 100
        scheduler.step()

        # Print epoch summary
        print(f"\n{'='*65}")
        print(f"  Epoch {epoch+1}/{EPOCHS} Summary:")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val   Loss: {val_loss/len(val_loader):.4f}   | Val   Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE)
            print(f"  ✅ New best model saved! (Val Acc: {val_acc:.2f}%)")
        print(f"{'='*65}\n")

    print(f"\n🎉 Training Complete!")
    print(f"   Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f"   Model saved to           : {MODEL_SAVE}")


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    train()
