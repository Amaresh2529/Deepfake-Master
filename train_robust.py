import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.swin_wavelet import SwinWavelet
from tqdm import tqdm
import os

# --- CONFIGURATION ---
DATA_DIR = r"datasets/CelebDF"
BATCH_SIZE = 16  # Smaller batch size for stability
LR = 1e-5        # Low Learning Rate (We are polishing, not learning from scratch)
EPOCHS = 2       # Quick fine-tuning
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean
    
    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)

def main():
    print(f"🚀 Starting Robustness Training (Fine-Tuning) on {DEVICE}...")

    # --- THE MAGIC SAUCE: HEAVY AUGMENTATION ---
    # We intentionally "ruin" the training images with noise and blur
    # so the model learns that Real images can look bad too.
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        
        # 1. Simulate Bad Lighting
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        
        # 2. Simulate Blur (Camera Shake)
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5))
        ], p=0.5), # Apply to 50% of images
        
        transforms.ToTensor(),
        
        # 3. Simulate Sensor Noise (Grain)
        transforms.RandomApply([
            AddGaussianNoise(0., 0.05)
        ], p=0.3),
        
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Validation stays clean (Standard Test)
    val_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load Data
    print("📂 Loading Celeb-DF Dataset...")
    train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- LOAD YOUR EXISTING BRAIN ---
    # We do NOT start from scratch. We load your 98% model.
    model = SwinWavelet(num_classes=2).to(DEVICE)
    
    # Load the Celeb-DF weights
    if os.path.exists("checkpoints/swin_celebdf.pth"):
        print("🧠 Loading existing 'swin_celebdf.pth' weights...")
        model.load_state_dict(torch.load("checkpoints/swin_celebdf.pth", map_location=DEVICE, weights_only=True))
    else:
        print("❌ Error: swin_celebdf.pth not found! Make sure you renamed swin_best.pth.")
        return

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # --- TRAINING LOOP ---
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} (Robustness)")
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            loop.set_postfix(acc=f"{100.*correct/total:.2f}%", loss=f"{loss.item():.4f}")

    # Save the new "Robust" model
    save_path = "checkpoints/swin_robust.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 Robust Model Saved: {save_path}")
    print("✅ Now update predict_video.py to use this file!")

if __name__ == "__main__":
    main()