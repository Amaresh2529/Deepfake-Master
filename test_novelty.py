import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.swin_wavelet import SwinWavelet
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

# --- CONFIGURATION ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Load the model we just saved
MODEL_PATH = "checkpoints/swin_celebdf.pth"

# Test ONLY on the validation set
TEST_DIR = r"datasets/CelebDF/val"

def main():
    print(f"🚀 Starting Novelty Evaluation on {DEVICE}...")
    
    # 1. Setup Data
    # We use the same stats as training, but NO random flipping (standard testing)
    test_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    try:
        test_data = datasets.ImageFolder(TEST_DIR, transform=test_transforms)
        test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
        print(f"✅ Loaded {len(test_data)} test images from {TEST_DIR}")
    except Exception as e:
        print(f"❌ Error: Could not find dataset at {TEST_DIR}")
        return

    # 2. Load Model
    model = SwinWavelet(num_classes=2).to(DEVICE)
    
    if os.path.exists(MODEL_PATH):
        print(f"Loading weights from {MODEL_PATH}...")
        model.load_state_dict(torch.load(MODEL_PATH))
    else:
        print(f"⚠️ Warning: Checkpoint {MODEL_PATH} not found! Testing with random weights (Results will be bad).")
    
    model.eval()

    # 3. Run Testing
    all_preds = []
    all_labels = []
    all_probs = []

    print("Running inference...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy()) # Probability of being 'Fake' (Class 1)

    # 4. Metrics
    acc = accuracy_score(all_labels, all_preds) * 100
    try:
        auc = roc_auc_score(all_labels, all_probs) * 100
    except:
        auc = 0.0 # Handle case with only one class

    print(f"\n🏆 FINAL RESULTS on Unseen Data (Celeb-DF):")
    print(f"   Accuracy: {acc:.2f}%")
    print(f"   AUC Score: {auc:.2f}%")

    # 5. Generate Confusion Matrix (Reviewers love this)
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('DeepFake Master Performance')
    plt.savefig('confusion_matrix.png')
    print("📊 Confusion Matrix saved as 'confusion_matrix.png'")

if __name__ == "__main__":
    main()