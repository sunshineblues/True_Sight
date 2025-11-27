# organize_cifake.py
import os
import shutil
from pathlib import Path

def organize_cifake():
    """
    Copy CIFAKE dataset into proper structure for training
    """
    print("📦 Organizing CIFAKE Dataset...")
    print("="*60)
    
    # Source paths
    source = {
        'train_real': Path('cifake_raw/train/REAL'),
        'train_fake': Path('cifake_raw/train/FAKE'),
        'test_real': Path('cifake_raw/test/REAL'),
        'test_fake': Path('cifake_raw/test/FAKE')
    }
    
    # Target paths
    target = {
        'train_real': Path('dataset/train/real'),
        'train_fake': Path('dataset/train/ai_generated'),
        'test_real': Path('dataset/test/real'),
        'test_fake': Path('dataset/test/ai_generated')
    }
    
    # Create target directories
    for path in target.values():
        path.mkdir(parents=True, exist_ok=True)
    
    # Copy files with progress
    print("\n📥 Copying training real images...")
    train_real_files = list(source['train_real'].glob('*.*'))
    for i, file in enumerate(train_real_files, 1):
        shutil.copy(file, target['train_real'])
        if i % 5000 == 0:
            print(f"   {i:,}/{len(train_real_files):,} copied...")
    print(f"   ✓ {len(train_real_files):,} real images copied")
    
    print("\n📥 Copying training AI images...")
    train_fake_files = list(source['train_fake'].glob('*.*'))
    for i, file in enumerate(train_fake_files, 1):
        shutil.copy(file, target['train_fake'])
        if i % 5000 == 0:
            print(f"   {i:,}/{len(train_fake_files):,} copied...")
    print(f"   ✓ {len(train_fake_files):,} AI images copied")
    
    print("\n📥 Copying testing real images...")
    test_real_files = list(source['test_real'].glob('*.*'))
    for file in test_real_files:
        shutil.copy(file, target['test_real'])
    print(f"   ✓ {len(test_real_files):,} real images copied")
    
    print("\n📥 Copying testing AI images...")
    test_fake_files = list(source['test_fake'].glob('*.*'))
    for file in test_fake_files:
        shutil.copy(file, target['test_fake'])
    print(f"   ✓ {len(test_fake_files):,} AI images copied")
    
    # Final verification
    print("\n" + "="*60)
    print("✅ DATASET ORGANIZATION COMPLETE!")
    print("="*60)
    
    train_real = len(list(target['train_real'].glob('*.*')))
    train_ai = len(list(target['train_fake'].glob('*.*')))
    test_real = len(list(target['test_real'].glob('*.*')))
    test_ai = len(list(target['test_fake'].glob('*.*')))
    
    print(f"\n📊 Final Dataset Structure:")
    print(f"   dataset/train/real/          → {train_real:,} images")
    print(f"   dataset/train/ai_generated/  → {train_ai:,} images")
    print(f"   dataset/test/real/           → {test_real:,} images")
    print(f"   dataset/test/ai_generated/   → {test_ai:,} images")
    print(f"\n   Total: {train_real + train_ai + test_real + test_ai:,} images")
    print("="*60)
    
    if train_real > 0 and train_ai > 0:
        print("\n🎉 SUCCESS! Your dataset is ready for training!")
        print("\n📝 Next steps:")
        print("   1. Run: python train_model.py")
        print("   2. Wait for training to complete (~2-3 hours)")
        print("   3. Use: python detect_image.py <image_path> to test")
    else:
        print("\n⚠️  Warning: Dataset organization failed!")

if __name__ == "__main__":
    organize_cifake()




import os
from PIL import Image

def verify_dataset():
    """
    Check dataset integrity
    """
    paths = {
        'Train Real': 'dataset/train/real',
        'Train AI': 'dataset/train/ai_generated',
        'Test Real': 'dataset/test/real',
        'Test AI': 'dataset/test/ai_generated'
    }
    
    print("Dataset Verification:")
    print("-" * 50)
    
    for name, path in paths.items():
        if os.path.exists(path):
            files = os.listdir(path)
            print(f"{name}: {len(files)} images")
            
            # Check if images are valid
            corrupted = 0
            for file in files[:10]:  # Check first 10
                try:
                    img = Image.open(os.path.join(path, file))
                    img.verify()
                except:
                    corrupted += 1
            
            if corrupted > 0:
                print(f"  Warning: {corrupted}/10 sample images corrupted")
        else:
            print(f"{name}: Path not found!")
    
    print("-" * 50)

verify_dataset()
