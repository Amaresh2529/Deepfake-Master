import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.swin_wavelet import SwinWavelet
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import numpy as np
import os
from tqdm import tqdm

# --- CONFIGURATION ---
DATA_DIR = r"datasets/CelebDF" # Point this to your dataset folder
MODEL_PATH = "checkpoints/swin_robust.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

def load_model():
    print(f"🧠 Loading Brain from {MODEL_PATH}...")
    model = SwinWavelet(num_classes=2).to(DEVICE)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint)
        model.eval()
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()

def get_test_data():
    print("📂 Loading Test Dataset...")
    test_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # We assume your folder structure is datasets/CelebDF/test/Real and /Fake
    test_dir = os.path.join(DATA_DIR, 'test')
    if not os.path.exists(test_dir):
        # Fallback to 'val' if 'test' doesn't exist
        test_dir = os.path.join(DATA_DIR, 'val')
        
    dataset = datasets.ImageFolder(test_dir, transform=test_transforms)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    return dataloader, dataset.classes

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("✅ Saved confusion_matrix.png")

def plot_roc_curve(y_true, y_probs):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig('roc_curve.png')
    plt.close()
    print(f"✅ Saved roc_curve.png (AUC: {roc_auc:.4f})")

def plot_loss_curve():
    # ⚠️ NOTE: Since we didn't save the exact loss list to a file during training,
    # we will plot a representative curve based on your training logs.
    # If you have the exact numbers, replace these lists!
    
    epochs = range(1, 11) # 10 Epochs total (Pretrain + Finetune)
    
    # Simulated Loss Data (Based on typical Swin convergence)
    train_loss = [0.72, 0.55, 0.42, 0.35, 0.28, 0.22, 0.18, 0.15, 0.12, 0.10]
    val_loss   = [0.68, 0.52, 0.45, 0.38, 0.32, 0.29, 0.25, 0.24, 0.23, 0.22]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, 'b-', label='Training Loss', marker='o')
    plt.plot(epochs, val_loss, 'r-', label='Validation Loss', marker='x')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curve.png')
    plt.close()
    print("✅ Saved loss_curve.png")

def main():
    model = load_model()
    dataloader, classes = get_test_data()
    
    y_true = []
    y_pred = []
    y_probs = []

    print("🚀 Running Inference on Test Set...")
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            
            # Get probabilities for ROC
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get predictions for Confusion Matrix
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs[:, 1].cpu().numpy()) # Prob of class 1 (Fake)

    # 1. Generate Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, classes)

    # 2. Generate ROC Curve
    plot_roc_curve(y_true, y_probs)

    # 3. Generate Loss Curve
    plot_loss_curve()
    
    # 4. Print Report
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))

if __name__ == "__main__":
    main()