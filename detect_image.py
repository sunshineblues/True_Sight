import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import sys

IMG_SIZE = 224
MODEL_PATH = 'model/ai_image_detector.h5'

def load_and_preprocess_image(image_path):
    """Load and preprocess image for prediction"""
    try:
        img = Image.open(image_path)
        img = img.convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def detect_ai_image(image_path):
    """Detect if image is AI-generated or real"""
    # Load the trained model
    print("Loading model...")
    model = keras.models.load_model(MODEL_PATH)
    
    # Preprocess image
    print(f"Processing image: {image_path}")
    img_array = load_and_preprocess_image(image_path)
    
    if img_array is None:
        return
    
    # Make prediction
    prediction = model.predict(img_array, verbose=0)
    confidence = prediction[0][0]
    
    # Interpret results
    if confidence > 0.5:
        result = "REAL IMAGE"
        confidence_percent = confidence * 100
    else:
        result = "AI-GENERATED IMAGE"
        confidence_percent = (1 - confidence) * 100
    
    print("\n" + "="*50)
    print(f"Result: {result}")
    print(f"Confidence: {confidence_percent:.2f}%")
    print("="*50)
    
    return result, confidence_percent

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_image.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    detect_ai_image(image_path)
