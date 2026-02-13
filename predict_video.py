import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
from models.swin_wavelet import SwinWavelet
import os

# --- CONFIGURATION ---
MODEL_PATH = "checkpoints/swin_robust.pth" # Uses your robust model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRAMES_TO_TEST = 40 # Increased frames for better average
SENSITIVITY_BOOST = True

def load_model():
    print(f"🧠 Loading Brain from {MODEL_PATH}...")
    model = SwinWavelet(num_classes=2).to(DEVICE)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint)
        model.eval()
        print("✅ Model loaded successfully!")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()

def get_augmentations(pil_img):
    # Standardize input
    base_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    imgs = [base_transform(pil_img)]
    
    if SENSITIVITY_BOOST:
        imgs.append(base_transform(transforms.functional.hflip(pil_img)))
    
    return torch.stack(imgs).to(DEVICE)

def calculate_blur_score(image):
    """Returns a score: Lower = Blurrier/More Compressed"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def predict_video(video_path, model):
    video_path = video_path.replace('&', '').replace("'", "").replace('"', "").strip()
    print(f"\n🎥 Analyzing Video: {os.path.basename(video_path)}")
    
    if not os.path.exists(video_path):
        print("❌ Error: File does not exist!")
        return

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # --- QUALITY CHECK ---
    # We grab a few frames to check if the video is "High Def" or "WhatsApp Quality"
    blur_scores = []
    for _ in range(5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, np.random.randint(0, total_frames))
        ret, frame = cap.read()
        if ret:
            blur_scores.append(calculate_blur_score(frame))
    
    avg_blur = np.mean(blur_scores) if blur_scores else 500
    is_low_quality = avg_blur < 100 # Threshold for "Bad Quality"
    print(f"   Quality Score: {avg_blur:.1f} ({'Low/Compressed' if is_low_quality else 'High/Clear'})")

    # --- SCANNING ---
    indices = np.linspace(0, total_frames - 1, FRAMES_TO_TEST, dtype=int)
    frame_scores = []
    skipped_glitches = 0
    
    print(f"   Scanning {len(indices)} frames...", end=" ")
    
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        
        # 1. Glitch Filter: Skip frames that are solid colors or empty
        if not ret or np.mean(frame) < 10 or np.var(frame) < 10: 
            skipped_glitches += 1
            continue
            
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            batch = get_augmentations(pil_img)
            
            with torch.no_grad():
                outputs = model(batch)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                fake_probs = probs[:, 1].cpu().numpy()
                frame_scores.append(np.mean(fake_probs))
                    
        except Exception:
            continue

    cap.release()
    print("Done!")
    
    if skipped_glitches > 5:
        print(f"   ⚠️ Warning: Skipped {skipped_glitches} corrupt/glitchy frames.")

    if not frame_scores:
        print("❌ Error: Analysis failed.")
        return

    # --- FINAL VERDICT LOGIC ---
    raw_score = np.mean(frame_scores)
    
    # ENGINEERING ADJUSTMENT:
    # If video is Low Quality, we penalize the Fake Score.
    # Why? Because compression artifacts often look like Fakes.
    # We trust the model LESS on blurry videos.
    final_score = raw_score
    if is_low_quality:
        penalty = 0.25 # Subtract 25% confidence
        final_score = max(0, raw_score - penalty)
        print(f"   ⚖️ Applied Low-Quality Penalty: -{penalty*100}% confidence")

    final_conf = final_score * 100

    print("-" * 40)
    # 0.50 is the standard coin-flip threshold
    if final_score > 0.50:
        print(f"🚨 VERDICT: FAKE VIDEO ({final_conf:.2f}% Confidence)")
        if is_low_quality:
            print("   (Note: Even with penalty, artifacts are strong)")
    else:
        print(f"✅ VERDICT: REAL VIDEO ({100 - final_conf:.2f}% Confidence)")
        if raw_score > 0.50:
             print("   (Originally flagged as Fake, but corrected for Low Quality)")
    print("-" * 40)

if __name__ == "__main__":
    brain = load_model()
    while True:
        video_input = input("\nDrag and Drop a video file here (or type 'exit'): ")
        if video_input.lower() == 'exit':
            break
        predict_video(video_input, brain)