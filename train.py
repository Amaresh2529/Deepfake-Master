import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
# Import our custom "Brain" (Swin Transformer + Wavelet)
from models.swin_wavelet import SwinWavelet 
import os
from tqdm import tqdm
import time

# --- CONFIGURATION (The "Control Panel") ---
# Lower batch size (16) is safer for Windows to avoid "Out of Memory" errors
BATCH_SIZE = 16  
LEARNING_RATE = 1e-4
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Path to the dataset we just organized
# It expects 'train' and 'val' folders inside this directory
DATA_DIR = r"datasets/CelebDF"

def main():
    print(f"🚀 Starting DeepFake Master Training on {DEVICE}...")
    print(f"📂 Loading Data from: {DATA_DIR}")

    # 1. Data Augmentation (Critical for Q1 Journals)
    # We add noise, flips, and color changes to make the model "tougher"
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Load the Folders
    try:
        train_data = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transforms)
        val_data = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=val_transforms)
    except FileNotFoundError:
        print(f"❌ Error: Could not find dataset at {DATA_DIR}")
        print("Did you run 'organize_genimage.py'?")
        return
    except Exception as e:
        print(f"❌ Unexpected Error: {e}")
        return

    # Create Data Loaders (The conveyer belts that feed images to the GPU)
    # num_workers=0 is safer on Windows to prevent crashes
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"✅ Data Loaded Successfully:")
    print(f"   - Training Images: {len(train_data)}")
    print(f"   - Validation Images: {len(val_data)}")

    # 3. Initialize the Brain (SwinWavelet)
    model = SwinWavelet(num_classes=2).to(DEVICE)
    
    # Loss Function (CrossEntropy is standard for Classification)
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer (AdamW is the gold standard for Transformers)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    
    # Learning Rate Scheduler (Slows down learning as it gets smarter)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 4. The Training Loop
    best_acc = 0.0
    
    # Create checkpoints folder if it doesn't exist
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # This creates the progress bar
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            # Forward Pass (Think)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward Pass (Learn)
            loss.backward()
            optimizer.step()
            
            # Stats
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            loop.set_postfix(loss=loss.item(), acc=100*correct/total)
        
        scheduler.step()
        train_acc = 100 * correct / total
        
        # Validation Phase (Test on data it hasn't seen)
        val_acc, val_loss = validate(model, val_loader, criterion)
        
        end_time = time.time()
        epoch_mins = (end_time - start_time) / 60
        
        print(f"\n📊 Epoch {epoch+1} Summary ({epoch_mins:.1f} mins):")
        print(f"   Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
        # Save the model if it's the best one so far
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/swin_best.pth")
            print("💾 New Best Model Saved!")
        print("-" * 50)

    print(f"\n🏆 Training Complete! Best Accuracy: {best_acc:.2f}%")

def validate(model, loader, criterion):
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    return (100 * correct / total), (running_loss / len(loader))

if __name__ == "__main__":
    main()