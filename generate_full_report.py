import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.swin_wavelet import SwinWavelet
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import numpy as np
import os
import time
from tqdm import tqdm

# --- CONFIG ---
DATA_DIR = r"datasets/CelebDF"
MODEL_PATH = "checkpoints/swin_robust.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

def load_model():
    model = SwinWavelet(num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

def calculate_eer(y_true, y_probs):
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    eer = brentq(lambda x : 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer * 100

def main():
    model = load_model()
    
    # Load Test Data
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'test'), transform=transform)
    dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    y_true, y_pred, y_probs = [], [], []
    
    # 1. Measure Speed (FPS)
    start_time = time.time()
    
    print("🚀 Calculating Advanced Metrics...")
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs[:, 1].cpu().numpy())

    total_time = time.time() - start_time
    total_images = len(test_dataset)
    fps = total_images / total_time

    # 2. Calculate Metrics
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred) * 100
    rec = recall_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred) * 100
    eer = calculate_eer(y_true, y_probs)
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc_score = auc(fpr, tpr) * 100

    # 3. Print Final Report Table
    print("\n" + "="*40)
    print("       🔬 FINAL RESEARCH REPORT       ")
    print("="*40)
    print(f"✅ Accuracy:       {acc:.2f}%")
    print(f"✅ AUC Score:      {auc_score:.2f}%")
    print(f"✅ F1-Score:       {f1:.2f}%")
    print("-" * 40)
    print(f"🔹 Precision:      {prec:.2f}% (Low False Alarms)")
    print(f"🔹 Recall:         {rec:.2f}% (Catches Fakes)")
    print(f"🔹 EER:            {eer:.2f}% (Equal Error Rate)")
    print(f"⚡ Speed:          {fps:.0f} FPS")
    print("="*40)

if __name__ == "__main__":
    main()