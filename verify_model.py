import torch
from models.swin_wavelet import SwinWavelet

def test_architecture():
    print("--- Verifying 'DeepFake Master' Architecture ---")
    
    # 1. Initialize Model
    try:
        model = SwinWavelet(num_classes=2)
        print("✅ Model initialized successfully.")
    except Exception as e:
        print(f"❌ Error initializing model: {e}")
        return

    # 2. Create Dummy Data (Batch size 2, 3 Channels, 224x224 Image)
    # This simulates what GenImage will send to the model
    dummy_input = torch.randn(2, 3, 224, 224)
    print(f"ℹ️  Input Shape: {dummy_input.shape}")

    # 3. Forward Pass
    try:
        output = model(dummy_input)
        print(f"✅ Forward pass successful.")
        print(f"ℹ️  Output Shape: {output.shape} (Should be [2, 2])")
        
        # Check if output makes sense (scores for Real vs Fake)
        print(f"ℹ️  Example Scores: {output.detach().numpy()}")
        
    except Exception as e:
        print(f"❌ Error during forward pass: {e}")
        print("Check your swin_wavelet.py dimensions!")

if __name__ == "__main__":
    test_architecture()