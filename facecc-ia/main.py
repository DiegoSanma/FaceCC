from app import app
from flask import request, jsonify
import torch
from utils import check_best, preprocess, get_embedding, SiameseArcFace
import numpy as np
import cv2
import os
import secrets
from joblib import load, dump as joblib_dump
import joblib
from insightface.app import FaceAnalysis
import tempfile
import time
from datetime import datetime
import json
import random
#from facenet_pytorch import InceptionResnetV1

clasificador_name = 'clasificador_caras.joblib'
clasificador = load(clasificador_name)
#model = SiameseArcFace()
model = FaceAnalysis(name='buffalo_l', root='./models')
model.prepare(ctx_id=0, det_size=(640,640))

def augment_image(img):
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

# Function to load threshold from system state
def load_threshold():
    try:
        with open('../system_state.json', 'r') as f:
            state = json.load(f)
            return state.get('recognition_threshold', 0.3)
    except:
        return 0.3  # Default fallback


@app.route('/facecc/facecc-ia/predict', methods=['POST'])    
def identify_face():
    t0 = time.time()
    file = request.files['file']
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.COLOR_BGR2RGB)

    t1 = time.time()
    # Generate face embedding using InsightFace
    embedding = get_embedding(model, img_cv2)

    if embedding is None:
        return jsonify({"name": "No face detected", "error": True}), 400

    t2 = time.time()
    
    # Get detailed match results with top-k candidates
    K_TOP_MATCHES = 3  # Configurable: number of top matches to log
    threshold = load_threshold()  # Load current threshold from config
    result = check_best(clasificador, embedding, threshold=threshold, top_k=K_TOP_MATCHES)
    
    t3 = time.time()
    
    # Log to file with detailed information
    log_path = os.path.join('..', 'logs', 'recognition.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Build log entry with top-k matches
    log_lines = []
    log_lines.append(f"{'='*80}")
    log_lines.append(f"[{timestamp}] Recognition Event")
    log_lines.append(f"Result: {result['name']}")
    log_lines.append(f"Confidence: {result.get('confidence', 0):.4f} | Threshold: {threshold:.2f}")
    log_lines.append(f"Timing: Embed={int((t2-t1)*1000)}ms | Match={int((t3-t2)*1000)}ms | Total={int((t3-t0)*1000)}ms")
    
    if 'top_matches' in result:
        log_lines.append(f"\nTop {K_TOP_MATCHES} Matches:")
        for i, match in enumerate(result['top_matches'], 1):
            log_lines.append(f"  {i}. {match['name']:<30} Prob: {match['probability']:.4f}")
    
    log_lines.append("")
    
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write('\n'.join(log_lines) + '\n')
    
    # Console output (simplified)
    print(f"[PREDICT] {result['name']} (conf: {result.get('confidence', 0):.3f}) | "
          f"Embed: {int((t2-t1)*1000)}ms | Match: {int((t3-t2)*1000)}ms | Total: {int((t3-t0)*1000)}ms")

    return jsonify(result)


@app.route('/facecc/facecc-ia/embed', methods=['POST'])
def generate_embedding():
    """Generate embeddings with augmentation for admin face registration using InsightFace"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400

    file = request.files['file']
    temp_path = None

    try:
        # Guardar archivo temporal
        temp_dir = tempfile.gettempdir()
        temp_filename = f"{secrets.token_hex(8)}.jpg"
        temp_path = os.path.join(temp_dir, temp_filename)
        file.save(temp_path)

        # Leer imagen
        img_cv2 = cv2.imread(temp_path)
        if img_cv2 is None:
            return jsonify({'error': 'Invalid image'}), 400
        
        # Convertir BGR a RGB para InsightFace
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)

        # Apply augmentation (generates 5 versions)
        aug_versions = augment_image(img_rgb)
        
        embeddings = []
        for aug_img in aug_versions:
            embedding = get_embedding(model, aug_img)
            if embedding is not None:
                embeddings.append(embedding.tolist())
        
        if not embeddings:
            return jsonify({'error': 'No face detected in any augmented image'}), 400

        # Borrar imagen temporal
        os.remove(temp_path)

        # Return all embeddings (5 versions)
        return jsonify({'embeddings': embeddings, 'count': len(embeddings)})
        
    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        print(f"Error generating embedding: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/facecc/facecc-ia/retrain', methods=['POST'])
def retrain_classifier():
    """Retrain SVM classifier with current embeddings"""
    from sklearn.svm import SVC
    from sklearn.preprocessing import LabelEncoder
    import glob
    
    try:
        # Use 'embeddings' directory if it exists (new structure), otherwise fall back to TUI_embeddings
        embeddings_dir = 'embeddings' if os.path.exists('embeddings') else 'TUI_embeddings'
        labels_file = os.path.join(embeddings_dir, 'labels.json')
        
        print(f"Using embeddings directory: {embeddings_dir}")
        
        if not os.path.exists(labels_file):
            return jsonify({'error': f'No labels file found in {embeddings_dir}'}), 400
        
        # Load labels
        with open(labels_file, 'r', encoding='utf-8') as f:
            labels_dict = json.load(f)
        
        # Load all embeddings
        X = []  # embeddings
        y = []  # labels
        
        npy_files = glob.glob(os.path.join(embeddings_dir, '*.npy'))
        
        for npy_file in npy_files:
            filename = os.path.basename(npy_file)
            
            if filename == 'labels.json':
                continue
            
            try:
                # Load embeddings (puede ser 1D o 2D si hay múltiples fotos)
                embeddings = np.load(npy_file, allow_pickle=False)
                
                # Get label (without .npy extension)
                label = filename  # Keep .npy for consistency with labels.json keys
                
                if embeddings.ndim == 1:
                    # Single embedding - verify it's valid
                    if len(embeddings) > 0 and not np.any(np.isnan(embeddings)):
                        X.append(embeddings)
                        y.append(label)
                elif embeddings.ndim == 2:
                    # Multiple embeddings for same person
                    for emb in embeddings:
                        if len(emb) > 0 and not np.any(np.isnan(emb)):
                            X.append(emb)
                            y.append(label)
                else:
                    print(f"Skipping {filename}: invalid dimensions {embeddings.ndim}")
                    
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                continue
        
        print(f"Loaded {len(X)} total samples from {len(npy_files)} files")
        print(f"Unique classes: {len(set(y))}")
        
        if len(X) == 0:
            return jsonify({'error': 'No valid embeddings found. Add people first.'}), 400
        
        if len(set(y)) < 2:
            return jsonify({'error': f'Need at least 2 different people to train. Currently have {len(set(y))} person(s).'}), 400
        
        # Verify all embeddings have same shape
        shapes = [emb.shape for emb in X]
        if len(set(shapes)) > 1:
            return jsonify({'error': f'Embeddings have different shapes: {set(shapes)}'}), 400
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Training with {len(X)} samples from {len(np.unique(y))} classes")
        print(f"Embedding shape: {X.shape}")
        
        # Train SVM classifier
        clf = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
        clf.fit(X, y)
        
        # Save classifier
        clasificador_path = 'clasificador_caras.joblib'
        joblib.dump(clf, clasificador_path)
        
        # Reload the classifier in memory
        global clasificador
        clasificador = clf
        
        # Log success
        print(f"Classifier retrained successfully!")
        print(f"  - Samples: {len(X)}")
        print(f"  - Classes: {len(np.unique(y))}")
        print(f"  - Class names: {list(np.unique(y))}")
        
        return jsonify({
            'success': True,
            'message': f'Classifier retrained with {len(X)} samples from {len(np.unique(y))} people',
            'samples': len(X),
            'classes': len(np.unique(y)),
            'class_names': [labels_dict.get(c, c) for c in np.unique(y)]
        })
        
    except Exception as e:
        print(f"Error retraining classifier: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == "__main__":
    app.run(port=7002, debug=True)