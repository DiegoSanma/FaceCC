"""
Script to train/retrain the SVM classifier from existing embeddings.
Reads embeddings from the embeddings/ directory and trains a new classifier.
Can be run multiple times to retrain with updated embeddings.
"""

import os
import numpy as np
from sklearn.svm import SVC
import joblib
import json
from glob import glob

# Paths
embeddings_dir = 'embeddings'
classifier_path = 'clasificador_caras.joblib'
labels_file = os.path.join(embeddings_dir, 'labels.json')

def load_embeddings():
    """Load all embeddings from the embeddings directory"""
    
    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"Labels file not found: {labels_file}\nRun 'python generate_embeddings.py' first!")
    
    # Load labels
    with open(labels_file, 'r', encoding='utf-8') as f:
        labels_dict = json.load(f)
    
    print(f"Found {len(labels_dict)} people in labels.json")
    
    X = []  # All embeddings
    y = []  # All labels (person identifiers)
    
    npy_files = glob(os.path.join(embeddings_dir, '*.npy'))
    
    print("\nLoading embeddings...")
    for npy_file in npy_files:
        filename = os.path.basename(npy_file)
        
        if filename == 'labels.json':
            continue
        
        # Get person identifier (remove .npy extension)
        person_id = filename.replace('.npy', '')
        
        try:
            # Load embeddings (2D array: multiple embeddings per person)
            embeddings = np.load(npy_file, allow_pickle=False)
            
            if embeddings.ndim == 1:
                # Single embedding
                if len(embeddings) > 0 and not np.any(np.isnan(embeddings)):
                    X.append(embeddings)
                    y.append(person_id)
            elif embeddings.ndim == 2:
                # Multiple embeddings for same person
                valid_count = 0
                for emb in embeddings:
                    if len(emb) > 0 and not np.any(np.isnan(emb)):
                        X.append(emb)
                        y.append(person_id)
                        valid_count += 1
                print(f"  ✅ {person_id}: {valid_count} embeddings")
            else:
                print(f"  ⚠️  {filename}: Invalid dimensions {embeddings.ndim}")
                
        except Exception as e:
            print(f"  ❌ Error loading {filename}: {e}")
            continue
    
    if len(X) == 0:
        raise ValueError("No valid embeddings found!")
    
    # Verify all embeddings have same shape
    shapes = [emb.shape for emb in X]
    if len(set(shapes)) > 1:
        raise ValueError(f'Embeddings have different shapes: {set(shapes)}')
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y, labels_dict

def train_classifier(X, y):
    """Train SVM classifier with RBF kernel"""
    
    n_samples = len(X)
    n_classes = len(np.unique(y))
    embedding_dim = X.shape[1]
    
    print("\n" + "="*60)
    print("TRAINING SVM CLASSIFIER")
    print("="*60)
    print(f"📊 Total samples: {n_samples}")
    print(f"📊 Number of people: {n_classes}")
    print(f"📊 Embedding dimension: {embedding_dim}")
    
    if n_classes < 2:
        raise ValueError(f"Need at least 2 different people to train. Currently have {n_classes}.")
    
    # Train SVM with RBF kernel (same hyperparameters as training notebook)
    print("\nTraining SVM (kernel='rbf', C=10, gamma='scale')...")
    clf = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    clf.fit(X, y)
    
    print("✅ Classifier trained successfully!")
    
    # Show class distribution
    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution:")
    for label, count in zip(unique, counts):
        print(f"  {label}: {count} samples")
    
    return clf

def main():
    print("\n" + "="*60)
    print("SVM CLASSIFIER TRAINING")
    print("="*60)
    
    try:
        # Step 1: Load embeddings
        X, y, labels_dict = load_embeddings()
        
        # Step 2: Train classifier
        classifier = train_classifier(X, y)
        
        # Step 3: Save classifier
        joblib.dump(classifier, classifier_path)
        print(f"\n💾 Classifier saved to: {classifier_path}")
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print("\nNext steps:")
        print("1. Restart the backend Flask app (facecc-ia/main.py)")
        print("2. The new classifier will be loaded automatically")
        print("3. Test face recognition in the web interface")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
    except ValueError as e:
        print(f"\n❌ ERROR: {e}")
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
