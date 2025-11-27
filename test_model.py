import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
from pathlib import Path
import random

IMG_SIZE = 224
MODEL_PATH = 'model/ai_image_detector.h5'

def test_model_on_samples():
    """Test model on sample images from test set"""
    
    print("="*60)
    print("MODEL TESTING ON SAMPLE IMAGES")
    print("="*60)
    
    # Load model
    print("\n🔄 Loading model...")
    model = keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded")
    
    # Get sample images
    real_path = Path('dataset/test/real')
    ai_path = Path('dataset/test/ai_generated')
    
    real_images = list(real_path.glob('*.*'))[:10]
    ai_images = list(ai_path.glob('*.*'))[:10]
    
    # Test real images
    print("\n" + "="*60)
    print("TESTING ON REAL IMAGES")
    print("="*60)
    
    real_correct = 0
    for img_path in real_images:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, 0)
        
        pred = model.predict(img_array, verbose=0)[0][0]
        predicted_class = "REAL" if pred >= 0.5 else "AI"
        
        if predicted_class == "REAL":
            real_correct += 1
            status = "✅"
        else:
            status = "❌"
        
        print(f"{status} {img_path.name:30s} → {predicted_class:4s} (prob: {pred:.4f})")
    
    print(f"\n📊 Real images correctly classified: {real_correct}/10 ({real_correct*10}%)")
    
    # Test AI images
    print("\n" + "="*60)
    print("TESTING ON AI-GENERATED IMAGES")
    print("="*60)
    
    ai_correct = 0
    for img_path in ai_images:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, 0)
        
        pred = model.predict(img_array, verbose=0)[0][0]
        predicted_class = "REAL" if pred >= 0.5 else "AI"
        
        if predicted_class == "AI":
            ai_correct += 1
            status = "✅"
        else:
            status = "❌"
        
        print(f"{status} {img_path.name:30s} → {predicted_class:4s} (prob: {pred:.4f})")
    
    print(f"\n📊 AI images correctly classified: {ai_correct}/10 ({ai_correct*10}%)")
    
    # Overall
    total_correct = real_correct + ai_correct
    print("\n" + "="*60)
    print(f"📊 OVERALL: {total_correct}/20 correct ({total_correct*5}%)")
    print("="*60)

if __name__ == "__main__":
    test_model_on_samples()

