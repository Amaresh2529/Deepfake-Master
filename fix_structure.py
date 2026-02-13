import os
import shutil

# Correct destination
DEST_DIR = os.path.join(os.getcwd(), "models")
FILE_NAME = "swin_wavelet.py"

def fix_project():
    print("🔍 Scanning for swin_wavelet.py...")

    # 1. Create 'models' folder if it doesn't exist
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)
        print(f"✅ Created folder: {DEST_DIR}")
        
    # 2. Create __init__.py (Essential for imports)
    init_path = os.path.join(DEST_DIR, "__init__.py")
    if not os.path.exists(init_path):
        with open(init_path, 'w') as f:
            pass
        print("✅ Created missing __init__.py")

    # 3. Find swin_wavelet.py anywhere in the project
    found_path = None
    for root, dirs, files in os.walk(os.getcwd()):
        if FILE_NAME in files:
            found_path = os.path.join(root, FILE_NAME)
            break
    
    # 4. Move it to the correct place
    if found_path:
        target_path = os.path.join(DEST_DIR, FILE_NAME)
        
        # If it's already in the right place, do nothing
        if os.path.samefile(os.path.dirname(found_path), DEST_DIR):
            print("✅ swin_wavelet.py is already in the correct folder!")
        else:
            shutil.move(found_path, target_path)
            print(f"🚀 MOVED {FILE_NAME}")
            print(f"   From: {found_path}")
            print(f"   To:   {target_path}")
            
            # Clean up empty 'backend' folder if it exists
            if "backend" in found_path:
                print("⚠️  Note: You had it inside 'backend'. I moved it to the main folder.")

    else:
        print("❌ ERROR: I could not find 'swin_wavelet.py' anywhere!")
        print("   Please create the file 'models/swin_wavelet.py' manually.")

if __name__ == "__main__":
    fix_project()