import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import zipfile

# Download dataset using Kaggle API
def download_dataset():
    print("Downloading CIFAKE dataset...")
    os.system('kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images')
    
    # Unzip
    with zipfile.ZipFile('cifake-real-and-ai-generated-synthetic-images.zip', 'r') as zip_ref:
        zip_ref.extractall('raw_dataset/')
    
    print("Dataset downloaded and extracted!")

# Organize dataset into train/test splits
def organize_dataset(train_split=0.8):
    """
    Organize downloaded images into train/test folders
    """
    print("Organizing dataset...")
    
    # Paths (adjust based on actual dataset structure)
    real_images_path = Path('raw_dataset/real')
    fake_images_path = Path('raw_dataset/fake')
    
    # Get all image files
    real_images = list(real_images_path.glob('*.png')) + list(real_images_path.glob('*.jpg'))
    fake_images = list(fake_images_path.glob('*.png')) + list(fake_images_path.glob('*.jpg'))
    
    print(f"Found {len(real_images)} real images")
    print(f"Found {len(fake_images)} fake images")
    
    # Split real images
    real_train, real_test = train_test_split(
        real_images, 
        train_size=train_split, 
        random_state=42
    )
    
    # Split fake images
    fake_train, fake_test = train_test_split(
        fake_images, 
        train_size=train_split, 
        random_state=42
    )
    
    # Copy files to organized structure
    print("Copying training images...")
    for img in real_train:
        shutil.copy(img, 'dataset/train/real/')
    
    for img in fake_train:
        shutil.copy(img, 'dataset/train/ai_generated/')
    
    print("Copying testing images...")
    for img in real_test:
        shutil.copy(img, 'dataset/test/real/')
    
    for img in fake_test:
        shutil.copy(img, 'dataset/test/ai_generated/')
    
    print("\nDataset organization complete!")
    print(f"Training set: {len(real_train)} real, {len(fake_train)} AI-generated")
    print(f"Testing set: {len(real_test)} real, {len(fake_test)} AI-generated")

# Run the setup
if __name__ == "__main__":
    download_dataset()
    organize_dataset(train_split=0.8)
