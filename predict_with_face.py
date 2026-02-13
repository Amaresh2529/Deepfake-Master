import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
from models.swin_wavelet import SwinWavelet
import os

# --- CONFIGURATION ---
MODEL_PATH = "checkpoints/swin_robust.pth"  # Your best robust model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRAMES_TO_TEST = 40

# Load Face Detector (Included in OpenCV)
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def load_model():
    print(f"🧠 Loading Brain from {MODEL_PATH}...")
    model = SwinWavelet(num_classes=2).to(DEVICE)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint)
        model.eval()
        print("✅ Model loaded!")
        return model
    except Exception as e:
        print(f"❌ Error: {e}")
        exit()

def get_augmentations(pil_img):
    # Standardize to 224x224 (The model expects a square face)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(pil_img).unsqueeze(0).to(DEVICE)

def predict_video(video_path, model):
    video_path = video_path.replace('&', '').replace("'", "").replace('"', "").strip()
    print(f"\n🎥 Analyzing Video: {os.path.basename(video_path)}")
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        print("❌ Error: Empty video.")
        return

    indices = np.linspace(0, total_frames - 1, FRAMES_TO_TEST, dtype=int)
    face_scores = []
    frames_with_faces = 0
    
    print(f"   Scanning for FACES in {len(indices)} frames...", end=" ")
    
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        
        if not ret: continue

        # --- STEP 1: DETECT FACE ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            continue # Skip frames with no human (e.g. Intro/Outro/Text)

        # Get the largest face
        (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
        
        # Crop the Face (Add a little margin)
        margin = int(w * 0.2)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)
        
        face_img_cv = frame[y1:y2, x1:x2]
        
        if face_img_cv.size == 0: continue

        # --- STEP 2: PREDICT ON FACE ONLY ---
        try:
            face_rgb = cv2.cvtColor(face_img_cv, cv2.COLOR_BGR2RGB)
            pil_face = Image.fromarray(face_rgb)
            
            input_tensor = get_augmentations(pil_face)
            
            with torch.no_grad():
                output = model(input_tensor)
                prob = torch.nn.functional.softmax(output, dim=1)
                fake_prob = prob[0][1].item()
                face_scores.append(fake_prob)
                frames_with_faces += 1
        except:
            continue

    cap.release()
    print(f"Done! Found faces in {frames_with_faces} frames.")

    if not face_scores:
        print("❌ Could not find any faces in this video.")
        print("   (The video might be all text, or the face detector missed it)")
        return

    avg_score = np.mean(face_scores)
    final_conf = avg_score * 100

    print("-" * 40)
    # Standard Threshold
    if avg_score > 0.50:
        print(f"🚨 VERDICT: FAKE PERSON ({final_conf:.2f}% Confidence)")
    else:
        print(f"✅ VERDICT: REAL PERSON ({100 - final_conf:.2f}% Confidence)")
    print("-" * 40)

if __name__ == "__main__":
    brain = load_model()
    while True:
        video_input = input("\nDrag and Drop a video file here (or type 'exit'): ")
        if video_input.lower() == 'exit':
            break
        predict_video(video_input, brain)