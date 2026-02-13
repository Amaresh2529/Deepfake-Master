import os
import shutil
import random
from tqdm import tqdm

# Configuration
SOURCE_DIR = r"datasets/CelebDF"
SPLIT_RATIO = 0.8  # 80% Training, 20% Validation

def setup_dirs():
    # Create train/val folders inside CelebDF
    for split in ['train', 'val']:
        for label in ['real', 'fake']:
            os.makedirs(os.path.join(SOURCE_DIR, split, label), exist_ok=True)

def move_images():
    print("🚀 Organizing Celeb-DF into Train/Val...")
    
    for label in ['real', 'fake']:
        # Path where images are currently sitting
        current_folder = os.path.join(SOURCE_DIR, label)
        
        # Get all images
        images = [f for f in os.listdir(current_folder) if f.endswith('.jpg')]
        random.shuffle(images)
        
        # Split
        split_point = int(len(images) * SPLIT_RATIO)
        train_imgs = images[:split_point]
        val_imgs = images[split_point:]
        
        print(f"📦 Processing {label}: {len(train_imgs)} Train, {len(val_imgs)} Val")
        
        # Move to Train
        for img in tqdm(train_imgs):
            src = os.path.join(current_folder, img)
            dst = os.path.join(SOURCE_DIR, 'train', label, img)
            shutil.move(src, dst)
            
        # Move to Val
        for img in tqdm(val_imgs):
            src = os.path.join(current_folder, img)
            dst = os.path.join(SOURCE_DIR, 'val', label, img)
            shutil.move(src, dst)

        # Remove the old empty folders to keep it clean
        try:
            os.rmdir(current_folder)
        except:
            pass

if __name__ == "__main__":
    setup_dirs()
    move_images()
    print("✅ Celeb-DF is ready for training!")