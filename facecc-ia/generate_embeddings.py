"""
Script to generate face embeddings from images in images_delete/CaraTui/
Uses InsightFace buffalo_l model with data augmentation.
Run this ONCE to process all images and save embeddings.
"""

import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis
import json
from glob import glob
import random

# Initialize InsightFace model
print("Loading InsightFace model...")
model = FaceAnalysis(name='buffalo_l', root='./models')
model.prepare(ctx_id=0, det_size=(640, 640))  # Use ctx_id=-1 for CPU only
print("Model loaded!")

# Paths
images_root = os.path.join('..', 'images_delete', 'CaraTui')
embeddings_dir = 'embeddings'
labels_file = os.path.join(embeddings_dir, 'labels.json')

os.makedirs(embeddings_dir, exist_ok=True)

def augment(img):
    """
    Apply data augmentation to increase training samples.
    Generates 5 versions: original + 4 augmented versions.
    """
    aug_imgs = [img]  # original included

    # 1) Horizontal flip
    aug_imgs.append(cv2.flip(img, 1))

    # 2) Brightness/contrast adjustment
    alpha = random.uniform(0.9, 1.1)   # contrast
    beta = random.uniform(-10, 10)     # brightness
    aug_imgs.append(cv2.convertScaleAbs(img, alpha=alpha, beta=beta))

    # 3) Gaussian blur
    aug_imgs.append(cv2.GaussianBlur(img, (3, 3), 0))

    # 4) Add slight noise
    noise = np.random.normal(0, 7, img.shape).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    aug_imgs.append(noisy)

    return aug_imgs

def get_embedding(img_path):
    """Extract face embeddings from image with augmentation"""
    img = cv2.imread(img_path)
    if img is None:
        return []
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply augmentation (generates 5 versions)
    aug_versions = augment(img_rgb)
    
    embeddings = []
    for aug_img in aug_versions:
        faces = model.get(aug_img)
        if len(faces) > 0:
            embeddings.append(faces[0].embedding)
    
    return embeddings

def process_dataset():
    """Process all images and save embeddings for each person"""
    labels_dict = {}  # person_folder -> display_name mapping
    
    person_folders = sorted([d for d in os.listdir(images_root) 
                            if os.path.isdir(os.path.join(images_root, d))])
    
    print(f"\nFound {len(person_folders)} people in dataset")
    print("="*60)
    
    total_embeddings = 0
    
    for person_folder in person_folders:
        person_path = os.path.join(images_root, person_folder)
        
        # Get all image files (jpg, jpeg, png, etc.)
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(glob(os.path.join(person_path, ext)))
        # Remove duplicates (Windows is case-insensitive)
        image_files = list(set(image_files))
        
        if not image_files:
            print(f"⚠️  {person_folder}: No images found")
            continue
        
        print(f"\n📁 Processing: {person_folder} ({len(image_files)} images)")
        
        embeddings_for_person = []
        failed_count = 0
        
        for img_path in image_files:
            embeddings = get_embedding(img_path)
            if embeddings:
                embeddings_for_person.extend(embeddings)
            else:
                failed_count += 1
                print(f"   ❌ No face detected: {os.path.basename(img_path)}")
        
        if embeddings_for_person:
            print(f"   ✅ Generated {len(embeddings_for_person)} embeddings ({len(image_files)} images × ~5 augmentations)")
            if failed_count > 0:
                print(f"   ⚠️  {failed_count} images failed")
            
            # Save embeddings for this person as a single .npy file
            npy_filename = f"{person_folder}.npy"
            npy_path = os.path.join(embeddings_dir, npy_filename)
            np.save(npy_path, np.array(embeddings_for_person))
            
            # Create display name (capitalize words)
            display_name = ' '.join(word.capitalize() for word in person_folder.split('_'))
            labels_dict[npy_filename] = display_name
            
            total_embeddings += len(embeddings_for_person)
        else:
            print(f"   ⚠️  No valid embeddings generated for {person_folder}")
    
    return labels_dict, total_embeddings

def main():
    print("\n" + "="*60)
    print("FACE EMBEDDINGS GENERATION")
    print("="*60)
    
    # Process all images and generate embeddings
    labels_dict, total_embeddings = process_dataset()
    
    if not labels_dict:
        print("\n❌ ERROR: No valid embeddings generated!")
        return
    
    # Save labels
    with open(labels_file, 'w', encoding='utf-8') as f:
        json.dump(labels_dict, f, indent=4, ensure_ascii=False)
    
    print("\n" + "="*60)
    print("✅ EMBEDDINGS GENERATION COMPLETE!")
    print("="*60)
    print(f"📊 Total people: {len(labels_dict)}")
    print(f"📊 Total embeddings: {total_embeddings}")
    print(f"💾 Embeddings saved to: {embeddings_dir}/")
    print(f"💾 Labels saved to: {labels_file}")
    print("\nNext step: Run 'python train_classifier.py' to train the SVM classifier")

if __name__ == "__main__":
    main()
