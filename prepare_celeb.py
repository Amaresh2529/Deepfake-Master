import cv2
import os
import glob
import random
from tqdm import tqdm

# --- CONFIGURATION (UPDATED WITH YOUR PATHS) ---
SOURCE_REAL_DIR = r"C:\Project\DeepFake_Master\datasets\CelebDF\Celeb-real"
SOURCE_FAKE_DIR = r"C:\Project\DeepFake_Master\datasets\CelebDF\Celeb-synthesis"

# We will save the extracted images into 'real' and 'fake' folders in the same main directory
DEST_DIR = r"C:\Project\DeepFake_Master\datasets\CelebDF"

# Settings
FRAMES_PER_VIDEO = 10  # Number of images to grab per video

def get_video_paths(folder):
    # Case-insensitive search for mp4
    return glob.glob(os.path.join(folder, "*.mp4"))

def extract_frames(video_paths, save_folder, label):
    os.makedirs(save_folder, exist_ok=True)
    
    print(f"🎥 Processing {len(video_paths)} videos for {label}...")
    
    count = 0
    for video_path in tqdm(video_paths):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            continue

        # Pick random frames spread out
        step = max(1, total_frames // FRAMES_PER_VIDEO)
        
        for i in range(FRAMES_PER_VIDEO):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ret, frame = cap.read()
            if ret:
                filename = f"{label}_{count}_{i}.jpg"
                cv2.imwrite(os.path.join(save_folder, filename), frame)
        
        cap.release()
        count += 1

if __name__ == "__main__":
    print("🚀 Starting Balanced Extraction...")
    
    # 1. Get List of Files
    real_videos = get_video_paths(SOURCE_REAL_DIR)
    fake_videos = get_video_paths(SOURCE_FAKE_DIR)
    
    num_real = len(real_videos)
    
    if num_real == 0:
        print("❌ Error: No videos found!")
        print(f"   Checked: {SOURCE_REAL_DIR}")
        print("   Please make sure the .mp4 files are actually inside that folder.")
        exit()

    print(f"📊 Stats: Found {num_real} Real Videos and {len(fake_videos)} Fake Videos.")
    
    # 2. BALANCE THE DATA
    # We shuffle the fakes and pick only 'num_real' of them to match the count.
    random.shuffle(fake_videos)
    balanced_fakes = fake_videos[:num_real] 
    
    print(f"⚖️ Balancing: Selecting {len(balanced_fakes)} fake videos to match the real count.")
    
    # 3. Run Extraction
    extract_frames(real_videos, os.path.join(DEST_DIR, "real"), "real")
    extract_frames(balanced_fakes, os.path.join(DEST_DIR, "fake"), "fake")
    
    print("✅ Done! Dataset is perfectly balanced.")