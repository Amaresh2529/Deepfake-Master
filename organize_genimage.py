import os
import shutil
import random
from tqdm import tqdm

# --- CONFIGURATION ---
# ⚠️ UPDATE THIS: Path to your downloaded extracted folder (containing real_pool, sd_pool, etc.)
SOURCE_DIR = r"C:\Users\madhu\Downloads\archive (4)"

# Target Directory (Your Project Folder)
DEST_DIR = r"C:\Project\DeepFake_Master\datasets\GenImage"

# Split Ratio (80% for training, 20% for testing)
SPLIT_RATIO = 0.8

def setup_dirs():
    # Create the standard PyTorch structure
    for split in ['train', 'val']:
        for label in ['real', 'fake']:
            os.makedirs(os.path.join(DEST_DIR, split, label), exist_ok=True)

def process_pool(pool_name, label_name, max_images=None):
    source_path = os.path.join(SOURCE_DIR, pool_name)
    if not os.path.exists(source_path):
        print(f"⚠️ Warning: Could not find {pool_name} at {source_path}")
        return

    images = [f for f in os.listdir(source_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    random.shuffle(images)
    
    if max_images:
        images = images[:max_images]
        
    split_idx = int(len(images) * SPLIT_RATIO)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]
    
    print(f"📦 Processing {pool_name} -> Label: {label_name}")
    print(f"   - Moving {len(train_imgs)} to TRAIN")
    print(f"   - Moving {len(val_imgs)} to VAL")

    # Move to Train
    for img in tqdm(train_imgs, desc=f"Copying {pool_name} Train"):
        shutil.copy(os.path.join(source_path, img), os.path.join(DEST_DIR, 'train', label_name, img))
        
    # Move to Val
    for img in tqdm(val_imgs, desc=f"Copying {pool_name} Val"):
        shutil.copy(os.path.join(source_path, img), os.path.join(DEST_DIR, 'val', label_name, img))

if __name__ == "__main__":
    print("🚀 Starting GenImage Organization...")
    setup_dirs()
    
    # 1. Process REAL Images (real_pool)
    # We take ALL real images
    process_pool('real_pool', 'real')
    
    # 2. Process FAKE Images (sd_pool + mj_pool)
    # We combine Stable Diffusion AND Midjourney to make your model "Universal"
    process_pool('sd_pool', 'fake') 
    process_pool('mj_pool', 'fake')
    
    print("\n✅ Organization Complete!")
    print(f"📂 Data is ready at: {DEST_DIR}")